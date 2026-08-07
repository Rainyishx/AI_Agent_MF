## New Architecture with more functions in new branch - v4-refactor

## Setup

```bash
cd chat_agent_v2
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env
# edit .env and paste your OpenRouter key


```bash
unzip SMT_0415.zip -d ./SMT_0415
export SMT_DATA_DIR=$(pwd)/SMT_0415   # or set in .env
```

Run it:

```bash
uvicorn main:app --reload
```


