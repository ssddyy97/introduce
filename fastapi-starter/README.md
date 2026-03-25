
# FastAPI Local Starter

간단한 로컬 웹사이트 스타터입니다. (FastAPI + Uvicorn + Jinja2)

## 1) 가상환경 만들기
**Windows (PowerShell)**
```pwsh
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2) 패키지 설치
```bash
pip install -r requirements.txt
```

## 3) 실행
프로젝트 루트에서:
```bash
uvicorn app.main:app --reload
```
브라우저에서 http://127.0.0.1:8000 접속

## 구조
```
fastapi-starter/
├─ app/
│  ├─ __init__.py
│  └─ main.py
├─ templates/
│  ├─ base.html
│  ├─ index.html
│  └─ thanks.html
├─ static/
│  └─ style.css
├─ requirements.txt
└─ README.md
```

## 다음 단계
- DB 추가: SQLModel/SQLAlchemy + SQLite
- 사용자 인증: fastapi-users
- 프론트 강화: HTMX/Alpine.js 또는 React/Vue
