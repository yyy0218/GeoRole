from pathlib import Path
import shutil

from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class BestLastCheckpointHook(Hook):
    """Expose best and last checkpoints with stable filenames."""

    priority = 'VERY_LOW'

    def __init__(self, best_name='best.pt', last_name='last.pt'):
        self.best_name = best_name
        self.last_name = last_name

    @staticmethod
    def _move_to_stable_name(src, dst):
        src = Path(src)
        dst = Path(dst)
        if not src.exists():
            return False
        if src.resolve() == dst.resolve():
            return True
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        shutil.move(str(src), str(dst))
        return True

    @staticmethod
    def _remove_matching(work_dir, patterns, keep):
        keep = {Path(path).resolve() for path in keep if Path(path).exists()}
        for pattern in patterns:
            for path in Path(work_dir).glob(pattern):
                if path.exists() and path.resolve() not in keep:
                    path.unlink()

    @staticmethod
    def _write_last_checkpoint(work_dir, ckpt_path):
        Path(work_dir, 'last_checkpoint').write_text(str(ckpt_path))

    @staticmethod
    def _update_message_hub(message_hub, key, value):
        if hasattr(message_hub, 'update_info'):
            message_hub.update_info(key, str(value))

    def after_train_epoch(self, runner):
        work_dir = Path(runner.work_dir)
        epoch_ckpts = sorted(work_dir.glob('epoch_*.pth'))
        if epoch_ckpts:
            last_ckpt = work_dir / self.last_name
            if self._move_to_stable_name(epoch_ckpts[-1], last_ckpt):
                self._write_last_checkpoint(work_dir, last_ckpt)
                self._update_message_hub(
                    runner.message_hub, 'last_ckpt', last_ckpt)
            self._remove_matching(
                work_dir,
                ['epoch_*.pth', 'last.pth'],
                keep=[last_ckpt])

    def after_val_epoch(self, runner, metrics=None):
        best_ckpt = runner.message_hub.get_info('best_ckpt')
        if best_ckpt:
            work_dir = Path(runner.work_dir)
            stable_best = work_dir / self.best_name
            if self._move_to_stable_name(best_ckpt, stable_best):
                self._update_message_hub(
                    runner.message_hub, 'best_ckpt', stable_best)
            self._remove_matching(
                work_dir,
                ['best_*.pth', 'best.pth'],
                keep=[stable_best])
