"""Compare counts only; lower event count != better accuracy."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--v3',default='hasil_testing_v3.json')
    p.add_argument('--v4',default='hasil_testing.json')
    args=p.parse_args()
    for name,file in [('V3',args.v3),('V4',args.v4)]:
        path=Path(file)
        if not path.is_file():
            print(f'{name}: file tidak ditemukan: {path}');continue
        report=json.loads(path.read_text(encoding='utf-8'))
        print(f"{name}: {report.get('event_count',len(report.get('events',[])))} kandidat | {report.get('processed_frames','?')} frames")
        for event in report.get('events',[]):
            print(f"  {event.get('time_seconds')}s person={event.get('person_id')} hand={event.get('hand','?')}")
    print('\nCatatan: hitungan event TIDAK membuktikan precision/recall; perlu ground-truth anotasi.')
if __name__=='__main__':main()
