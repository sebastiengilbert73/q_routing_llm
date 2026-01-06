import requests
url = "http://127.0.0.1:11434/api/tags"
try:
    r = requests.get(url)
    print(r.json())
except Exception as e:
    print(e)
