// YuNet face detection and SFace embeddings, matching OpenCV's implementation.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';

ort.env.logLevel = 'error'; // the SFace file triggers hundreds of harmless warnings
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

const DETECT_SIZE = 640; // the detector's fixed input size
const FACE_SIZE = 112;
const MIN_CONFIDENCE = 0.7;
const MAX_OVERLAP = 0.3;
const STRIDES = [8, 16, 32];
// Where SFace expects the eyes, nose and mouth corners in a 112 x 112 picture.
const TARGET = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
let detector;
let recognizer;

export class FaceError extends Error {}

export async function loadModels() {
  detector = await ort.InferenceSession.create('/models/face_detection_yunet_2023mar.onnx');
  recognizer = await ort.InferenceSession.create('/models/face_recognition_sface_2021dec.onnx');
}

function makeCanvas(size) {
  const canvas = new OffscreenCanvas(size, size);
  return canvas.getContext('2d', { willReadFrequently: true });
}

/** Pixels as a 1 x 3 x size x size tensor; order lists the canvas channels to use. */
function toTensor(context, size, order) {
  const { data } = context.getImageData(0, 0, size, size);
  const area = size * size;
  const values = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    for (let c = 0; c < 3; c++) values[c * area + i] = data[4 * i + order[c]];
  }
  return new ort.Tensor('float32', values, [1, 3, size, size]);
}

function overlap(a, b) {
  const width = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
  const height = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  if (width <= 0 || height <= 0) return 0;
  const shared = width * height;
  return shared / (a.w * a.h + b.w * b.h - shared);
}

async function detect(image) {
  const scale = DETECT_SIZE / Math.max(image.width, image.height);
  const context = makeCanvas(DETECT_SIZE);
  context.fillRect(0, 0, DETECT_SIZE, DETECT_SIZE);
  context.drawImage(image, 0, 0, image.width * scale, image.height * scale);
  const input = toTensor(context, DETECT_SIZE, [2, 1, 0]); // YuNet wants BGR
  const output = await detector.run({ [detector.inputNames[0]]: input });

  const found = [];
  for (const stride of STRIDES) {
    const [cls, obj, box, points] = ['cls', 'obj', 'bbox', 'kps'].map(name => output[`${name}_${stride}`].data);
    const columns = DETECT_SIZE / stride;
    for (let i = 0; i < cls.length; i++) {
      const clamp = value => Math.min(1, Math.max(0, value));
      const score = Math.sqrt(clamp(cls[i]) * clamp(obj[i]));
      if (score < MIN_CONFIDENCE) continue;
      const column = i % columns;
      const row = Math.floor(i / columns);
      const w = Math.exp(box[4 * i + 2]) * stride;
      const h = Math.exp(box[4 * i + 3]) * stride;
      const landmarks = TARGET.map((_, n) => [
        (points[10 * i + 2 * n] + column) * stride / scale,
        (points[10 * i + 2 * n + 1] + row) * stride / scale,
      ]);
      found.push({
        score, w, h, landmarks,
        x: (column + box[4 * i]) * stride - w / 2,
        y: (row + box[4 * i + 1]) * stride - h / 2,
      });
    }
  }
  found.sort((a, b) => b.score - a.score);
  return found.reduce(
    (kept, face) => kept.some(other => overlap(other, face) > MAX_OVERLAP) ? kept : [...kept, face], []);
}

/** Least-squares rotation, scale and shift that moves the landmarks onto TARGET. */
function alignment(points) {
  const mean = list => [0, 1].map(axis => list.reduce((sum, p) => sum + p[axis], 0) / list.length);
  const [fromX, fromY] = mean(points);
  const [toX, toY] = mean(TARGET);
  let cos = 0;
  let sin = 0;
  let size = 0;
  points.forEach(([px, py], i) => {
    const x = px - fromX, y = py - fromY, u = TARGET[i][0] - toX, v = TARGET[i][1] - toY;
    cos += x * u + y * v;
    sin += x * v - y * u;
    size += x * x + y * y;
  });
  const a = cos / size, b = sin / size;
  return [a, b, -b, a, toX - a * fromX + b * fromY, toY - b * fromX - a * fromY];
}

function unit(vector) {
  const length = Math.hypot(...vector);
  return vector.map(value => value / length);
}

/** Unit-length embedding of the only face in an ImageBitmap. */
export async function embed(image) {
  const faces = await detect(image);
  if (!faces.length) throw new FaceError('কোনো মুখ পাওয়া যায়নি।');
  if (faces.length > 1) throw new FaceError('একাধিক মুখ দেখা যাচ্ছে। একজন করে দিন।');
  const context = makeCanvas(FACE_SIZE);
  context.setTransform(...alignment(faces[0].landmarks));
  context.drawImage(image, 0, 0);
  const input = toTensor(context, FACE_SIZE, [0, 1, 2]); // SFace wants RGB
  const output = await recognizer.run({ [recognizer.inputNames[0]]: input });
  return unit(Array.from(output[recognizer.outputNames[0]].data));
}

export const similarity = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);

export function average(vectors) {
  return unit(vectors[0].map((_, i) => vectors.reduce((sum, vector) => sum + vector[i], 0)));
}
