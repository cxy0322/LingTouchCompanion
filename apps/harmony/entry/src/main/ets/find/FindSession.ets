import nativeEntry from 'libentry.so';
import { NativeEntry, CameraState } from '../../cpp/types/libentry/index';
import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { image } from '@kit.ImageKit';

const core: NativeEntry = nativeEntry as NativeEntry;
const resources: string[] = ['find_models.tsv', 'coco.labels.tsv', 'world-s.labels.tsv',
  'world-m.labels.tsv', 'coco.ms', 'world14.ms', 'world14m.ms'];

async function deployModels(ctx: common.UIAbilityContext): Promise<string> {
  const directory = ctx.filesDir + '/find-models-v1';
  if (!fs.accessSync(directory)) fs.mkdirSync(directory);
  for (const name of resources) {
    const raw = await ctx.resourceManager.getRawFileContent('models/' + name);
    const path = directory + '/' + name;
    if (fs.accessSync(path) && fs.statSync(path).size === raw.byteLength) continue;
    const temporary = path + '.part';
    const file = fs.openSync(temporary, fs.OpenMode.CREATE | fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
    try {
      let offset = 0;
      while (offset < raw.byteLength) {
        const count = Math.min(65536, raw.byteLength - offset);
        const chunk = raw.buffer.slice(raw.byteOffset + offset, raw.byteOffset + offset + count);
        const written: number = await fs.write(file.fd, chunk);
        if (written <= 0 || written > count) throw new Error('寻物模型写入不完整');
        offset += written;
      }
    } finally {
      fs.closeSync(file);
    }
    fs.renameSync(temporary, path);
  }
  return directory;
}

export class FindSession {
  private target: string = '';
  private epoch: number = -1;
  private generation: number = 0;
  private busy: boolean = false;
  private near: boolean = false;
  private directory: string = '';
  private notify: (s: string) => void;
  private clearDots: () => void;

  constructor(notify: (s: string) => void, clearDots: () => void) {
    this.notify = notify;
    this.clearDots = clearDots;
  }

  stop(): void {
    if (!this.target) return;
    this.generation++;
    this.target = '';
    core.findReset();
    if (this.near) this.clearDots();
    this.near = false;
  }

  running(): boolean { return this.busy; }

  poll(ctx: common.UIAbilityContext, target: string, camera: CameraState): void {
    if (target !== this.target || this.epoch !== camera.previewEpoch) this.stop();
    if (!target) return;
    if (!camera.receiving || camera.lastFrameAgeMs < 0 || camera.lastFrameAgeMs > 900) {
      this.stop();
      this.notify('等待 CS30 深度和彩色流');
      return;
    }
    if (this.busy) return;
    this.target = target;
    this.epoch = camera.previewEpoch;
    const frame: ArrayBuffer | undefined = core.findTake();
    if (!frame) return;
    this.busy = true;
    this.step(ctx, frame, this.generation).catch((error: Error) => {
      this.notify('连续寻物异常：' + error.message);
    });
  }

  private async step(ctx: common.UIAbilityContext, frame: ArrayBuffer, generation: number): Promise<void> {
    try {
      if (!this.directory) this.directory = await deployModels(ctx);
      if (generation !== this.generation) return;
      const source = image.createImageSource(frame);
      try {
        const map = await source.createPixelMap({ desiredPixelFormat: image.PixelMapFormat.RGBA_8888 });
        try {
          const info = await map.getImageInfo();
          const width = info.size.width;
          const height = info.size.height;
          const pixels = new ArrayBuffer(width * height * 4);
          await map.readPixelsToBuffer(pixels);
          if (generation !== this.generation) return;
          const result: string = await core.findProcess(pixels, width, height, this.directory);
          if (generation !== this.generation) return;
          const near = result.includes('近距点位');
          if (this.near && !near) this.clearDots();
          this.near = near;
          this.notify(result);
        } finally {
          await map.release();
        }
      } finally {
        await source.release();
      }
    } catch (error) {
      if (generation === this.generation) {
        this.stop();
        core.submitText('不找了');
        this.notify('连续寻物停止：' + String(error));
      }
    } finally {
      this.busy = false;
    }
  }
}
