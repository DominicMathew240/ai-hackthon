import ast

with open("server/routers/scans.py", "r") as f:
    lines = f.readlines()

new_lines = []
skip = False

for i, line in enumerate(lines):
    if '@router.post("/{scan_id}/suggest-label"' in line:
        skip = True
    elif skip and line.startswith('@router.post("/{scan_id}/review-label"'):
         skip = False
         new_lines.append(line)
    elif not skip:
        # Also remove the import
        if 'from server.ml.label_suggestion import' in line:
            continue
        new_lines.append(line)

with open("server/routers/scans.py", "w") as f:
    f.writelines(new_lines)
