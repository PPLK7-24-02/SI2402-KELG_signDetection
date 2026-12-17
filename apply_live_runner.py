"""Run from safe-space-hand_detection to insert only the live publisher hooks."""
from pathlib import Path
from datetime import datetime
import ast
import shutil

runner = Path(__file__).resolve().parent / "safe_space_1x_fixed.py"
module = runner.with_name("live_frame_publisher.py")
if not runner.is_file() or not module.is_file():
    raise SystemExit("Letakkan script ini dan live_frame_publisher.py di folder runner Python.")

source = runner.read_text(encoding="utf-8-sig")
hooks = [
    "from live_frame_publisher import LiveFramePublisher",
    "LiveFramePublisher.from_env(kind)",
    "live.publish(view)",
    "live.close()",
]
found = [hook in source for hook in hooks]
if all(found):
    print("Hook live publisher sudah tersedia. Tidak ada perubahan.")
    raise SystemExit(0)
if any(found):
    raise SystemExit("Integrasi live sebagian sudah tersedia. Tidak mengubah runner; periksa 4 hook di README.")

replacements = [
    ("from api_client import ApiClient", "from api_client import ApiClient\nfrom live_frame_publisher import LiveFramePublisher"),
    ("    next_save = 0.0", "    next_save = 0.0\n    live = LiveFramePublisher.from_env(kind)"),
    ("                cv2.imshow(title, view)", "                cv2.imshow(title, view)\n                if live is not None:\n                    live.publish(view)"),
    ("        reader.close()", "        reader.close()\n        if live is not None:\n            live.close()"),
]
updated = source
for old, new in replacements:
    if updated.count(old) != 1:
        raise SystemExit(f"Anchor runner berbeda: {old!r}. Tidak ada perubahan.")
    updated = updated.replace(old, new, 1)
ast.parse(updated)
backup = runner.with_name(f"safe_space_1x_fixed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.bak")
shutil.copy2(runner, backup)
temp = runner.with_suffix(".py.tmp")
temp.write_text(updated, encoding="utf-8")
temp.replace(runner)
print(f"Live publisher terpasang. Backup: {backup.name}")
