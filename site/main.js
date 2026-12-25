import { average, embed, FaceError, loadModels, similarity } from './faces.js';

// Same limits as attendance/matching.py.
const MATCH_THRESHOLD = 0.60;
const SAME_PERSON_THRESHOLD = 0.363;
const MIN_MARGIN = 0.05;
const MAX_PHOTOS = 5;
const ACTIONS = ['camera', 'enrollCamera', 'enrollFile', 'markCamera', 'markFile'];

const $ = id => document.getElementById(id);
const say = message => { $('status').textContent = message; };
let people = []; // { name, template, time }; kept in memory only
let stream = null;

function setBusy(busy) {
  for (const id of ACTIONS) $(id).disabled = busy;
  if (!stream) $('enrollCamera').disabled = $('markCamera').disabled = true;
}

function identify(vector) {
  const ranked = people
    .map(person => ({ person, score: similarity(vector, person.template) }))
    .sort((a, b) => b.score - a.score);
  if (!ranked.length || ranked[0].score < MATCH_THRESHOLD) return null;
  if (ranked[1] && ranked[0].score - ranked[1].score < MIN_MARGIN) return null;
  return ranked[0].person;
}

function render() {
  $('rows').replaceChildren(...people.map(person => {
    const row = document.createElement('tr');
    const status = person.time ? `উপস্থিত, ${person.time}` : 'অনুপস্থিত';
    for (const text of [person.name, status]) {
      const cell = document.createElement('td');
      cell.textContent = text;
      row.append(cell);
    }
    const remove = document.createElement('button');
    remove.textContent = 'মুছুন';
    remove.setAttribute('aria-label', `${person.name}-কে মুছুন`);
    remove.onclick = () => {
      people = people.filter(other => other !== person);
      render();
      say(`${person.name}-এর সব তথ্য মুছে গেছে।`);
    };
    const cell = document.createElement('td');
    cell.append(remove);
    row.append(cell);
    return row;
  }));
}

async function enroll(images) {
  const name = $('name').value.normalize('NFC').trim().replace(/\s+/g, ' ');
  if (!name) throw new FaceError('আগে নাম লিখুন।');
  if (!$('consent').checked) throw new FaceError('আগে মানুষটির সম্মতি নিন, তারপর টিক দিন।');
  if (people.some(person => person.name === name)) throw new FaceError('এই নামে একজন আছেন।');
  if (images.length > MAX_PHOTOS) throw new FaceError('সর্বোচ্চ ৫টি ছবি দিন।');
  const vectors = [];
  for (const image of images) vectors.push(await embed(image));
  if (vectors.some(vector => similarity(vectors[0], vector) < SAME_PERSON_THRESHOLD)) {
    throw new FaceError('ছবিগুলো একই মানুষের মনে হচ্ছে না।');
  }
  const template = average(vectors);
  const twin = people.find(person => similarity(person.template, template) >= MATCH_THRESHOLD);
  if (twin) throw new FaceError(`এই মুখ ${twin.name} নামে আগেই আছে।`);
  people = [...people, { name, template, time: null }];
  $('name').value = '';
  $('consent').checked = false;
  say(`${name} যোগ হয়েছেন। ছবি রাখা হয়নি।`);
}

async function mark([image]) {
  const person = identify(await embed(image));
  if (!person) { say('চেনা যায়নি। কিছু লেখা হয়নি।'); return; }
  if (person.time) { say(`${person.name}-এর হাজিরা আগেই নেওয়া হয়েছে।`); return; }
  const time = new Date().toLocaleTimeString('bn-BD', { hour: 'numeric', minute: '2-digit' });
  people = people.map(other => other === person ? { ...person, time } : other);
  say(`${person.name} উপস্থিত।`);
}

async function perform(action, getImages) {
  setBusy(true);
  say('দেখা হচ্ছে...');
  let images = [];
  try {
    images = await getImages();
    await action(images);
    render();
  } catch (error) {
    if (!(error instanceof FaceError)) console.error(error);
    say(error instanceof FaceError ? error.message : 'ছবিটি পড়া যায়নি। অন্য ছবি দিন।');
  } finally {
    images.forEach(image => image.close());
    setBusy(false);
  }
}

const fromCamera = async () => [await createImageBitmap($('video'))];
const fromFiles = input => {
  const files = [...input.files];
  input.value = '';
  return () => Promise.all(files.map(file => createImageBitmap(file)));
};

$('load').onclick = async () => {
  $('load').disabled = true;
  say('মডেল নামছে...');
  try {
    await loadModels();
  } catch (error) {
    console.error(error);
    $('load').disabled = false;
    say('মডেল নামানো যায়নি। ইন্টারনেট দেখে আবার চেষ্টা করুন।');
    return;
  }
  $('load').hidden = true;
  $('app').hidden = false;
  say('প্রস্তুত। আগে একজনকে যোগ করুন।');
};
$('camera').onclick = async () => {
  if (stream) {
    stream.getTracks().forEach(track => track.stop());
    stream = null;
  } else {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
      $('video').srcObject = stream;
      await $('video').play();
    } catch {
      stream?.getTracks().forEach(track => track.stop());
      stream = null;
      say('ক্যামেরা চালু করা যায়নি। ব্রাউজারে অনুমতি দিন।');
    }
  }
  $('video').hidden = !stream;
  $('camera').textContent = stream ? 'ক্যামেরা বন্ধ' : 'ক্যামেরা চালু';
  setBusy(false);
};
$('enrollCamera').onclick = () => perform(enroll, fromCamera);
$('markCamera').onclick = () => perform(mark, fromCamera);
$('enrollFile').onchange = event => event.target.files.length && perform(enroll, fromFiles(event.target));
$('markFile').onchange = event => event.target.files.length && perform(mark, fromFiles(event.target));
