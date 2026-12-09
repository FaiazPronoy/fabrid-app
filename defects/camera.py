import base64
import binascii
import io

from PIL import Image, UnidentifiedImageError

from defects import icons

PREFIX = "data:image/jpeg;base64,"
MAX_BYTES = 12 * 1024 * 1024
STORAGE_KEY = "fd-camera"


class CaptureError(Exception):
    pass


def html() -> str:
    return (
        "<div class='fd-cam' data-state='idle'>"
        "<div class='fd-cam-bar'>"
        f"<button type='button' class='fd-cam-start' data-cam='start'>{icons.svg('camera')}"
        "<span>Take photo</span></button>"
        "<label class='fd-cam-pick'><span>Camera</span>"
        "<select data-cam='device' aria-label='Camera'>"
        "<option value=''>Default camera</option></select></label></div>"
        "<div class='fd-cam-view' hidden>"
        "<video playsinline muted aria-label='Camera preview'></video>"
        "<div class='fd-cam-flash'></div>"
        "<div class='fd-cam-controls'>"
        "<button type='button' class='fd-shutter' data-cam='shoot'>Capture and analyse</button>"
        "<button type='button' class='fd-cam-close' data-cam='stop'>Close camera</button>"
        "</div></div>"
        "<p class='fd-cam-msg' role='status' aria-live='polite'></p></div>"
    )


def decode(data: str) -> Image.Image:
    if not data or not data.startswith(PREFIX):
        raise CaptureError("The camera sent no picture. Press Take photo and try again.")
    try:
        raw = base64.b64decode(data[len(PREFIX) :], validate=True)
    except (binascii.Error, ValueError) as error:
        raise CaptureError("The camera picture arrived damaged. Take it again.") from error
    if len(raw) > MAX_BYTES:
        raise CaptureError("The camera picture is too large. Choose a lower camera resolution.")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise CaptureError("The camera picture could not be read. Take it again.") from error


SCRIPT = """
  const camKey = '__KEY__';
  let camStream = null;
  const camRoot = () => document.querySelector('.fd-cam');
  const camSay = (text) => {
    const box = camRoot() && camRoot().querySelector('.fd-cam-msg');
    if (box) { box.textContent = text; }
  };
  const camSaved = () => {
    try { return localStorage.getItem(camKey) || ''; } catch (error) { return ''; }
  };
  const camRemember = (id) => {
    try { localStorage.setItem(camKey, id); } catch (error) {}
  };
  const camList = async () => {
    const root = camRoot();
    if (!root || !navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) { return; }
    const pick = root.querySelector('[data-cam=device]');
    const devices = (await navigator.mediaDevices.enumerateDevices())
      .filter((d) => d.kind === 'videoinput');
    const chosen = camSaved();
    pick.replaceChildren();
    const first = document.createElement('option');
    first.value = '';
    first.textContent = 'Default camera';
    pick.append(first);
    devices.forEach((d, i) => {
      const option = document.createElement('option');
      option.value = d.deviceId;
      option.textContent = d.label || `Camera ${i + 1}`;
      pick.append(option);
    });
    pick.value = devices.some((d) => d.deviceId === chosen) ? chosen : '';
  };
  const camStop = () => {
    if (camStream) { camStream.getTracks().forEach((t) => t.stop()); }
    camStream = null;
    const root = camRoot();
    if (!root) { return; }
    if (root.dataset.state !== 'captured') { root.dataset.state = 'idle'; }
    root.querySelector('.fd-cam-view').hidden = true;
  };
  const camReason = (error) => {
    const name = error && error.name;
    if (name === 'NotAllowedError') {
      return 'Camera permission was refused. Allow the camera in the address bar, '
        + 'then press Take photo again.';
    }
    if (name === 'NotFoundError' || name === 'OverconstrainedError') {
      return 'No camera was found. For a phone on USB, set the phone\\'s USB mode to '
        + 'Webcam, then choose it under Camera.';
    }
    if (name === 'NotReadableError') {
      return 'The camera is busy in another app. Close that app and try again.';
    }
    return `The camera could not start (${name || 'unknown error'}).`;
  };
  const camStart = async () => {
    const root = camRoot();
    if (!root) { return; }
    const media = navigator.mediaDevices;
    if (!window.isSecureContext || !media || !media.getUserMedia) {
      camSay('This browser allows the camera only on an https address or on this computer. '
        + 'Use Upload instead, or open the app on its https link.');
      return;
    }
    root.dataset.state = 'idle';
    camStop();
    root.dataset.state = 'starting';
    camSay('Starting the camera...');
    const id = root.querySelector('[data-cam=device]').value;
    const video = id
      ? { deviceId: { exact: id }, width: { ideal: 1920 }, height: { ideal: 1080 } }
      : { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } };
    try {
      camStream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    } catch (error) {
      root.dataset.state = 'idle';
      camSay(camReason(error));
      return;
    }
    const view = root.querySelector('.fd-cam-view');
    const player = view.querySelector('video');
    player.srcObject = camStream;
    view.hidden = false;
    await player.play().catch(() => {});
    root.dataset.state = 'live';
    const track = camStream.getVideoTracks()[0];
    const setting = track && track.getSettings ? track.getSettings() : {};
    if (setting.deviceId) { camRemember(setting.deviceId); }
    await camList();
    if (setting.deviceId) { root.querySelector('[data-cam=device]').value = setting.deviceId; }
    const label = track ? track.label || 'Camera' : 'Camera';
    camSay(`${label} is on. Frame the fabric, then press Capture and analyse.`);
    root.querySelector('[data-cam=shoot]').focus({ preventScroll: true });
  };
  const camShoot = () => {
    const root = camRoot();
    const player = root && root.querySelector('video');
    if (!camStream || !player || !player.videoWidth) {
      camSay('The camera is not ready yet. Wait a moment and press Capture again.');
      return;
    }
    const side = Math.max(player.videoWidth, player.videoHeight);
    const scale = Math.min(1, 1920 / side);
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(player.videoWidth * scale);
    canvas.height = Math.round(player.videoHeight * scale);
    canvas.getContext('2d').drawImage(player, 0, 0, canvas.width, canvas.height);
    const data = canvas.toDataURL('image/jpeg', 0.92);
    root.dataset.state = 'captured';
    const flash = root.querySelector('.fd-cam-flash');
    flash.classList.remove('fd-flash');
    void flash.offsetWidth;
    flash.classList.add('fd-flash');
    const box = document.querySelector('#fd-shot textarea, #fd-shot input');
    if (!box) {
      camSay('The page is not ready to receive the photo. Reload the page and try again.');
      return;
    }
    const proto = box.tagName === 'TEXTAREA' ? HTMLTextAreaElement : HTMLInputElement;
    Object.getOwnPropertyDescriptor(proto.prototype, 'value').set.call(box, data);
    box.dispatchEvent(new Event('input', { bubbles: true }));
    camSay('Photo taken. Analysing...');
    setTimeout(camStop, 180);
  };
  document.addEventListener('click', (event) => {
    const control = event.target.closest('[data-cam]');
    if (!control || control.tagName === 'SELECT') { return; }
    const action = control.dataset.cam;
    if (action === 'start') { camStart(); }
    if (action === 'shoot') { camShoot(); }
    if (action === 'stop') { camStop(); camSay('Camera closed.'); }
  });
  document.addEventListener('change', (event) => {
    const pick = event.target.closest('[data-cam=device]');
    if (!pick) { return; }
    camRemember(pick.value);
    if (camStream) { camStart(); }
  });
  if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    navigator.mediaDevices.addEventListener('devicechange', camList);
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { camStop(); }
  });
  const camAfter = new MutationObserver(() => {
    const root = camRoot();
    const go = document.getElementById('fd-go');
    if (!root || !go || root.dataset.state !== 'captured') { return; }
    if (/Working/.test(go.textContent || '')) {
      root.dataset.seen = 'busy';
    } else if (root.dataset.seen === 'busy') {
      root.dataset.seen = '';
      root.dataset.state = 'idle';
      camSay('Analysed. Press Take photo for the next picture.');
    }
  });
  camAfter.observe(document.body, { childList: true, subtree: true, characterData: true });
  const camWait = setInterval(() => {
    if (camRoot()) { clearInterval(camWait); camList(); }
  }, 300);
""".replace("__KEY__", STORAGE_KEY)
