# main.py
from __future__ import annotations

import os
import re
import json
import uuid
import asyncio
from typing import List, Dict, Optional
from pathlib import Path

from fastapi import FastAPI, Request, Form, Query, Body
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv
from markupsafe import Markup, escape
from io import BytesIO
from fastapi.responses import StreamingResponse

import google.generativeai as genai

# ---------------- Env & App bootstrap ----------------
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)

app = FastAPI(title="Local FastAPI Starter")

# 정적 리소스 / 템플릿
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# ---------------- In-memory stores ----------------
SUBMISSIONS: List[Dict] = []
TASKS: Dict[str, Dict] = {}   # job_id -> {"status": "pending|done|error", "result":..., "error":...}
TASK_LIMIT = 500               # 메모리 보호용 상한

# (옵션) 단순 커버 임시 저장소
COVER_RESULTS: Dict[str, Dict] = {}

# ---------------- Gemini init (가용 모델 조회 + 자동 폴백) ----------------
API_KEY = os.environ.get("GEMINI_API_KEY", "")
PREF_NAME = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
GEM_MODEL = None
PICKED_MODEL: Optional[str] = None
AVAILABLE_MODELS: List[str] = []

if API_KEY:
    genai.configure(api_key=API_KEY)
    try:
        models = list(genai.list_models())
        AVAILABLE_MODELS = [
            m.name.replace("models/", "")
            for m in models
            if "generateContent" in getattr(m, "supported_generation_methods", [])
        ]
        candidates = [
            "gemini-1.5-flash",
            "gemini-1.5-flash-8b",
            PREF_NAME,
            "gemini-1.5-pro",
            "gemini-2.0-flash",
        ]
        PICKED_MODEL = next((c for c in candidates if c in AVAILABLE_MODELS), None)
        if not PICKED_MODEL and AVAILABLE_MODELS:
            PICKED_MODEL = AVAILABLE_MODELS[0]
        if PICKED_MODEL:
            GEM_MODEL = genai.GenerativeModel(PICKED_MODEL)
            print(f" Using Gemini model: {PICKED_MODEL}")
        else:
            print(" generateContent 지원 모델이 없습니다. 결제/지역/권한 확인 필요.")
    except Exception as e:
        print(f" 모델 조회 실패: {e}")
else:
    print(" GEMINI_API_KEY가 설정되지 않았습니다.")

# ---------------- Utilities ----------------
def clamp_tasks():
    """TASKS 상한 초과 시 오래된 작업부터 제거"""
    if len(TASKS) > TASK_LIMIT:
        for jid in list(TASKS.keys())[: len(TASKS) - TASK_LIMIT]:
            TASKS.pop(jid, None)

def extract_json(text: str) -> str:
    """
    모델 응답에서 JSON만 안정적으로 추출.
    - ``` 로 감싼 코드블록 제거
    - 첫 번째 '{'부터 마지막 '}'까지 슬라이스
    """
    if not text:
        return ""
    s = text.strip()
    if s.startswith("```"):
        # 맨 앞의 ```[lang]? 과 맨 뒤의 ``` 제거
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
        s = s.strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return s[start : end + 1]
    return s

# ---------------- Prompt helpers ----------------
def make_analysis_prompt(data: Dict) -> str:
    data_str = json.dumps(data, ensure_ascii=False, indent=2)
    return f"""
당신은 IT 기업 채용 담당자이자 전문 진로 컨설턴트입니다.
아래 JSON으로 제공된 지원자의 스펙 데이터를 분석하여 IT 기업 지원에 대한 종합 진단을 한국어로 제공하세요.

--- 스펙 데이터 ---
{data_str}

--- 규칙 ---
1) 반드시 JSON만 출력.
2) 스키마를 정확히 준수.
3) radar_scores는 0~5 점수.

RESPONSE_SCHEMA:
{{
  "recommended_role": "단 하나의 직무명(예: 백엔드 개발자)",
  "strengths": ["강점1","강점2","강점3"],
  "weaknesses": ["약점1","약점2","약점3"],
  "advice": "5줄 이내의 구체적인 조언",
  "radar_scores": {{"전공_적합성":0,"학업_성취도":0,"어학_경쟁력":0,"자격증_보유":0,"실무_경험":0}}
}}
""".strip()

async def run_gemini_analysis(data: Dict, timeout: int = 60) -> Dict:
    if not GEM_MODEL:
        return {"error": "GEMINI_API_KEY가 설정되지 않았거나, 사용 가능한 모델이 없습니다."}
    prompt = make_analysis_prompt(data)

    def _call_sync():
        return GEM_MODEL.generate_content(prompt)

    try:
        resp = await asyncio.wait_for(asyncio.to_thread(_call_sync), timeout=timeout)
        text = extract_json((resp.text or "").strip())
        if not text:
            return {"error": "Gemini 응답이 비었습니다."}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"error": "JSON 파싱 실패", "raw": text[:800]}
    except asyncio.TimeoutError:
        return {"error": f"Gemini 호출 타임아웃 ({timeout}s 초과)"}
    except Exception as e:
        return {
            "error": f"Gemini 호출 실패: {e}",
            "picked_model": PICKED_MODEL,
            "available_models": AVAILABLE_MODELS[:20],
        }

def make_cv_prompt(analysis: Dict) -> str:
    return f"""
너는 IT 취업 컨설턴트이자 이력서/자소서 카피라이터다.
다음 분석 결과를 참고해서 각 항목을 한국어로 300자 내외로 작성하라.

분석결과(JSON):
{json.dumps(analysis, ensure_ascii=False, indent=2)}

출력은 반드시 JSON 한 덩어리만:
{{ "지원_동기": "...", "입사_후_포부": "...", "성장_배경": "...", "성격_및_장단점": "..." }}
""".strip()

async def run_gemini_cv(analysis: Dict, timeout: int = 60) -> Dict:
    if not GEM_MODEL:
        return {"error": "GEMINI_API_KEY가 설정되지 않았습니다."}
    prompt = make_cv_prompt(analysis)

    def _call_sync():
        return GEM_MODEL.generate_content(prompt)

    try:
        resp = await asyncio.wait_for(asyncio.to_thread(_call_sync), timeout=timeout)
        text = extract_json((resp.text or "").strip())
        return json.loads(text)
    except asyncio.TimeoutError:
        return {"error": f"Gemini 호출 타임아웃 ({timeout}s 초과)"}
    except Exception as e:
        return {"error": f"Gemini 호출 실패: {e}"}

def make_cover_prompt(analysis: Dict, keywords: list[str]) -> str:
    kw = ", ".join(keywords or [])
    rec = analysis.get("recommended_role", "IT 직무")
    strengths = ", ".join(analysis.get("strengths", []))
    weaknesses = ", ".join(analysis.get("weaknesses", []))
    return f"""
당신은 IT 취업 전문 작가입니다. 아래 분석 요약과 '강조 키워드'를 가장 중요한 메시지로 삼아,
자기소개서 4개 항목을 각각 280~340자 내외로 한국어로 작성하세요.

[분석 요약]
- 추천 직무: {rec}
- 강점: {strengths}
- 약점: {weaknesses}

[강조 키워드]
- {kw if kw else "선택 없음"}

지침:
1) 반드시 JSON만 출력.
2) 각 항목은 현실적인 근거/경험 서술 포함.
3) 키워드가 문장 전체 톤과 근거 선택에 반영되도록.
4) RESPONSE_SCHEMA를 준수.

RESPONSE_SCHEMA:
{{ "지원_동기": "내용...", "입사_후_포부": "내용...", "성장_배경": "내용...", "성격_및_장단점": "내용..." }}
""".strip()

# ---------------- Routes ----------------
@app.get("/", response_class=HTMLResponse)
async def splash(request: Request, delay: Optional[int] = Query(default=None)):
    return templates.TemplateResponse("splash.html", {"request": request})

@app.get("/home", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})

@app.get("/service", response_class=HTMLResponse)
async def service(request: Request):
    return templates.TemplateResponse("service.html", {"request": request, "count": len(SUBMISSIONS)})

# 사용자가 입력한 스펙을 받아 Job 생성 → /loading으로 리다이렉트
@app.post("/analyze")
async def analyze(
    # 학력
    b_type: str = Form("4년제 대학교"),
    b_sch: str = Form(""),
    b_dept: str = Form(""),
    b_gpa: str = Form(""),
    m_sch: str = Form(""),
    m_dept: str = Form(""),
    m_gpa: str = Form(""),
    p_sch: str = Form(""),
    p_dept: str = Form(""),
    p_gpa: str = Form(""),
    # 어학/자격/성향
    toeic: Optional[int] = Form(0),
    opic: str = Form("미입력"),
    certs: str = Form(""),
    self_intro: str = Form(""),
    # 경력
    career1_period: str = Form(""),
    career1_company: str = Form(""),
    career1_role: str = Form(""),
    career2_period: str = Form(""),
    career2_company: str = Form(""),
    career2_role: str = Form(""),
    career3_period: str = Form(""),
    career3_company: str = Form(""),
    career3_role: str = Form(""),
    # 교육
    edu1_org: str = Form(""),
    edu1_course: str = Form(""),
    edu1_period: str = Form(""),
    edu2_org: str = Form(""),
    edu2_course: str = Form(""),
    edu2_period: str = Form(""),
    edu3_org: str = Form(""),
    edu3_course: str = Form(""),
    edu3_period: str = Form(""),
):
    if not (b_sch or m_sch or p_sch):
        return RedirectResponse(url="/service?err=학교를+최소+1개는+입력해+주세요", status_code=303)

    payload = {
        "학력_학사": f"{b_sch} / {b_dept} / {b_gpa} ({b_type})",
        "학력_석사": f"{m_sch} / {m_dept} / {m_gpa}",
        "학력_박사": f"{p_sch} / {p_dept} / {p_gpa}",
        "토익점수": toeic,
        "오픽등급": opic,
        "자격증": certs,
        "자기소개서_성향_강점": self_intro,
        "경력1": f"{career1_period} / {career1_company} / {career1_role}",
        "경력2": f"{career2_period} / {career2_company} / {career2_role}",
        "경력3": f"{career3_period} / {career3_company} / {career3_role}",
        "교육1": f"{edu1_org} / {edu1_course} / {edu1_period}",
        "교육2": f"{edu2_org} / {edu2_course} / {edu2_period}",
        "교육3": f"{edu3_org} / {edu3_course} / {edu3_period}",
    }

    job_id = uuid.uuid4().hex
    TASKS[job_id] = {"status": "pending", "result": None, "error": None}
    clamp_tasks()

    async def _worker(jid: str, data: Dict):
        try:
            result = await run_gemini_analysis(data)
            if "error" in result:
                TASKS[jid] = {"status": "error", "result": None, "error": result["error"]}
            else:
                TASKS[jid] = {"status": "done", "result": result, "error": None}
        except Exception as e:
            TASKS[jid] = {"status": "error", "result": None, "error": str(e)}

    asyncio.create_task(_worker(job_id, payload))
    return RedirectResponse(url=f"/loading?job={job_id}", status_code=303)

# 로딩 페이지
@app.get("/loading", response_class=HTMLResponse)
async def loading(request: Request, job: str):
    return templates.TemplateResponse("loading.html", {"request": request, "job": job})

# 상태 폴링 API
@app.get("/api/analysis/{job_id}")
async def analysis_status(job_id: str):
    info = TASKS.get(job_id)
    if not info:
        return JSONResponse({"status": "not_found"}, status_code=404)
    out = {"status": info["status"]}
    if info["status"] == "done":
        out["result"] = info["result"]
    if info["status"] == "error":
        out["error"] = info["error"]
    return out

# 결과 페이지
@app.get("/result", response_class=HTMLResponse)
async def result(request: Request, job: Optional[str] = Query(default=None)):
    info = TASKS.get(job) if job else None
    if not info:
        info = {"status": "not_found"}
    return templates.TemplateResponse("result.html", {"request": request, "job": job, "info": info})

# 데모 제출/감사/API 유지
@app.post("/submit")
async def submit(name: str = Form(...), message: str = Form("")):
    SUBMISSIONS.append({"name": name, "message": message})
    return RedirectResponse(url="/thanks", status_code=303)

@app.get("/thanks", response_class=HTMLResponse)
async def thanks(request: Request):
    return templates.TemplateResponse("thanks.html", {"request": request})

@app.get("/api/submissions")
async def api_submissions():
    return {"total": len(SUBMISSIONS), "items": SUBMISSIONS}

# favicon 404 소음 제거
@app.get("/favicon.ico")
async def favicon():
    path = os.path.join("static", "favicon.ico")
    if os.path.exists(path):
        return RedirectResponse(url="/static/favicon.ico", status_code=307)
    return Response(status_code=204)

# 헬스체크 & 사용가능 모델 확인
@app.get("/health")
async def health(debug: int = 0):
    data = {"ok": True, "gemini": bool(GEM_MODEL)}
    data["model"] = PICKED_MODEL or "N/A"
    if debug:
        data["available_models"] = AVAILABLE_MODELS
        data["pref_name"] = PREF_NAME
    return data

# ---------- Cover / CV 기능 ----------
@app.get("/cover", response_class=HTMLResponse)
async def cover(request: Request, job: Optional[str] = Query(default=None)):
    # 추천 직무 표시용
    rec_role = None
    if job and (info := TASKS.get(job)) and info.get("status") == "done":
        rec_role = info["result"].get("recommended_role")
    return templates.TemplateResponse("cover.html", {"request": request, "job": job, "recommended_role": rec_role})

@app.post("/api/cv_generate")
async def cv_generate(job: str = Form(...)):
    info = TASKS.get(job)
    if not info or info.get("status") != "done":
        return JSONResponse({"ok": False, "error": "유효한 분석 작업을 찾을 수 없습니다."}, status_code=400)
    cv = await run_gemini_cv(info["result"])
    if "error" in cv:
        return JSONResponse({"ok": False, "error": cv["error"]}, status_code=500)
    return {"ok": True, "cv": cv}

@app.post("/cv_submit")
async def cv_submit(
    job: Optional[str] = Form(default=None),
    motive: str = Form(""),
    vision: str = Form(""),
    growth: str = Form(""),
    personality: str = Form(""),
):
    # 단순 데모 저장
    SUBMISSIONS.append({
        "type": "cv",
        "job": job,
        "지원_동기": motive,
        "입사_후_포부": vision,
        "성장_배경": growth,
        "성격_및_장단점": personality,
    })
    return RedirectResponse(url="/thanks", status_code=303)

@app.post("/cover/submit")
async def cover_submit(data: Dict = Body(...)):
    job = data.get("job") or uuid.uuid4().hex
    COVER_RESULTS[job] = {
        "job": job,
        "motive": data.get("motive", ""),
        "vision": data.get("vision", ""),
        "background": data.get("background", ""),
        "personality": data.get("personality", ""),
        "keywords": data.get("keywords", []),
    }
    return {"ok": True, "job": job}

@app.get("/cover/result", response_class=HTMLResponse)
async def cover_result(request: Request, job: str):
    cv = COVER_RESULTS.get(job)
    if not cv:
        return templates.TemplateResponse("error.html", {"request": request, "msg": "자기소개서를 찾을 수 없습니다."})
    return templates.TemplateResponse("cover_result.html", {"request": request, "cv": cv})

@app.post("/api/cover/auto")
async def api_cover_auto(payload: Dict = Body(...)):
    """
    payload: { "job": "<job_id>", "keywords": ["성실성","창의성", ...] }
    """
    if not GEM_MODEL:
        return {"error": "GEMINI_API_KEY가 설정되지 않았습니다."}
    job = (payload or {}).get("job")
    keywords = (payload or {}).get("keywords") or []
    info = TASKS.get(job)
    if not info or info.get("status") != "done":
        return {"error": "해당 작업의 분석 결과를 찾을 수 없습니다."}
    analysis = info.get("result", {})
    prompt = make_cover_prompt(analysis, keywords)
    try:
        resp = await asyncio.to_thread(GEM_MODEL.generate_content, prompt)
        text = extract_json((resp.text or "").strip())
        if not text:
            return {"error": "Gemini 응답이 비었습니다."}
        try:
            cv = json.loads(text)
        except json.JSONDecodeError:
            return {"error": "JSON 파싱 실패", "raw": text[:600]}
        return {"ok": True, "cv": cv, "keywords": keywords}
    except Exception as e:
        return {"error": f"Gemini 호출 실패: {e}"}
def nl2br(value: str | None) -> Markup:
    if value is None:
        return Markup("")
    s = str(value).replace("\r\n", "\n").replace("\r", "\n")  # 윈도우 개행 정규화
    return Markup(escape(s).replace("\n", "<br>\n"))

templates.env.filters["nl2br"] = nl2br

@app.post("/api/export/docx")
async def export_docx(payload: Dict = Body(...)):
    """
    payload: {
      "job": str,
      "motive": str,
      "vision": str,
      "background": str,
      "personality": str,
      "keywords": [str, ...]
    }
    """
    try:
      from docx import Document
      from docx.shared import Pt
      from docx.oxml.ns import qn
    except ImportError:
      return JSONResponse({"error":"python-docx 미설치"}, status_code=500)

    doc = Document()

    # 본문 기본 폰트(한글 포함)
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Malgun Gothic"
    font.size = Pt(11)
    # 한글 폰트 적용
    try:
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")
    except Exception:
        pass

    title = doc.add_paragraph()
    run = title.add_run("자기소개서")
    run.bold = True
    run.font.size = Pt(16)

    def add_section(heading: str, text: str):
        doc.add_paragraph()  # spacing
        h = doc.add_paragraph()
        r = h.add_run(heading)
        r.bold = True
        r.font.size = Pt(12)
        # 본문: 줄바꿈 유지
        text = (text or "").replace("\r\n","\n").replace("\r","\n")
        for line in text.split("\n"):
            p = doc.add_paragraph(line)

    add_section("1. 지원 동기", payload.get("motive",""))
    add_section("2. 입사 후 포부", payload.get("vision",""))
    add_section("3. 성장 배경", payload.get("background",""))
    add_section("4. 성격 및 장단점", payload.get("personality",""))

    kws = payload.get("keywords") or []
    if kws:
        add_section("강조 키워드", " ".join(f"#{k}" for k in kws))

    # 파일로 반환
    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    filename = f"cover_{payload.get('job','doc')}.docx"
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    return StreamingResponse(buf, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document", headers=headers)