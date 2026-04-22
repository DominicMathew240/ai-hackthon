import re

with open("server/routers/chat.py", "r") as f:
    content = f.read()

# Instead of doing complex string manipulation via regex, let's just rewrite the whole file 
# since it's only 165 lines long. Let's cat the file.
