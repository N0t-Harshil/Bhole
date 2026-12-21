"""STT data plan: ~500 h main set (teacher labels for AMI/VoxPopuli/People's Speech, human LibriSpeech) and a
disjoint ~50 h human-labelled fine-tune set.  -> data/stt500_todo.jsonl (to relabel), data/stt500_libri.jsonl,
data/stt_ft50.jsonl"""
import json, os, random
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
src = lambda p: ("ami" if "\\ami\\" in p else "vox" if "voxpopuli" in p else "peoples" if "peoples" in p
                 else "ls-clean" if "clean" in p else "ls-other")
by = {}
for l in open("data/bhole_stt_train_mix.jsonl", encoding="utf-8"):
    r = json.loads(l); by.setdefault(src(r["path"].lower()), []).append(r)
MAIN = {"peoples": 170, "vox": 120, "ami": 60, "ls-clean": 70, "ls-other": 80}
FT = {"ls-clean": 15, "ls-other": 15, "ami": 10, "vox": 10}
rng = random.Random(20261213)
main, ft = {}, []
for k, rows in by.items():
    rng.shuffle(rows)
    def take(hours, start):
        tot, i = 0.0, start
        while i < len(rows) and tot < hours * 3600:
            tot += rows[i]["duration"]; i += 1
        return rows[start:i], i
    m, i = take(MAIN.get(k, 0), 0)
    main[k] = m
    if k in FT:
        f, _ = take(FT[k], i); ft += f
w = lambda path, rows: open(path, "w", encoding="utf-8").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
w("data/stt500_todo.jsonl", main["peoples"] + main["vox"] + main["ami"])
w("data/stt500_libri.jsonl", main["ls-clean"] + main["ls-other"])
w("data/stt_ft50.jsonl", ft)
for k, m in main.items(): print(f"main {k}: {len(m)} clips {sum(r['duration'] for r in m) / 3600:.1f} h")
print(f"fine-tune: {len(ft)} clips {sum(r['duration'] for r in ft) / 3600:.1f} h")
