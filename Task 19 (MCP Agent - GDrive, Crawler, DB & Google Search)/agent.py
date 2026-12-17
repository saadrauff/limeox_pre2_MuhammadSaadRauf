import os
import re
import json
import sqlite3
import shutil
import asyncio
from pathlib import Path

import serpapi
from dotenv import load_dotenv
from google import genai

# LlamaIndex & MCP Imports
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_NAME = BASE_DIR / "students.db"
BACKUP_NAME = BASE_DIR / "students_backup_before_multi_subject.db"

load_dotenv(BASE_DIR / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

MODEL = "gemini-3.5-flash-lite"

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY missing in .env file.")

if not SERPAPI_KEY:
    raise ValueError("SERPAPI_KEY missing in .env file.")

# Standard Gemini client (for routing, search & DB answers)
llm = genai.Client(api_key=GOOGLE_API_KEY)

# SerpApi client
search_client = serpapi.Client(api_key=SERPAPI_KEY)


# ============================================================
# 2. SAMPLE STUDENT DATA
# ============================================================

FIRST_NAMES = [
    "Ali", "Ahmed", "Saad", "Hassan", "Usman",
    "Hamza", "Bilal", "Zain", "Abdullah", "Umar",
    "Ayesha", "Fatima", "Hira", "Zara", "Maryam",
    "Sana", "Noor", "Amna", "Iqra", "Laiba"
]

LAST_NAMES = ["Khan", "Rauf", "Malik", "Ahmed", "Sheikh"]

SUBJECTS = [
    "Python",
    "Artificial Intelligence",
    "Database",
    "Machine Learning",
    "Computer Networks"
]

DEPARTMENTS = [
    "Software Engineering",
    "Computer Science",
    "Information Technology",
    "Data Science"
]

GRADES = ["A+", "A", "B+", "B", "C"]


# ============================================================
# 3. DATABASE CONNECTION & SETUP
# ============================================================

def get_connection():
    conn = sqlite3.connect(DATABASE_NAME)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def create_database():
    print("\nInitializing database...")
    conn = sqlite3.connect(DATABASE_NAME)
    cursor = conn.cursor()

    tables = {
        row[0]
        for row in cursor.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }

    old_structure = False
    incomplete_structure = False

    if "students" in tables:
        columns = {
            row[1]
            for row in cursor.execute("PRAGMA table_info(students)").fetchall()
        }
        if "subject" in columns and "grade" in columns:
            old_structure = True
        elif "grades" in tables:
            grade_count = cursor.execute("SELECT COUNT(*) FROM grades").fetchone()[0]
            student_count = cursor.execute("SELECT COUNT(*) FROM students").fetchone()[0]
            if student_count > 0 and grade_count == 0:
                incomplete_structure = True

    if old_structure or incomplete_structure:
        conn.commit()
        conn.close()
        if not BACKUP_NAME.exists():
            shutil.copy2(DATABASE_NAME, BACKUP_NAME)
            print("Old database backup created.")
        conn = sqlite3.connect(DATABASE_NAME)
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys = OFF")
        cursor.execute("DROP TABLE IF EXISTS grades")
        cursor.execute("DROP TABLE IF EXISTS students")
        conn.commit()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            roll_no INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS grades (
            grade_id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_no INTEGER NOT NULL,
            subject TEXT NOT NULL,
            grade TEXT NOT NULL,
            FOREIGN KEY (roll_no) REFERENCES students(roll_no) ON DELETE CASCADE,
            UNIQUE (roll_no, subject)
        )
    """)

    conn.commit()

    student_count = cursor.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    grade_count = cursor.execute("SELECT COUNT(*) FROM grades").fetchone()[0]

    if student_count == 0 and grade_count == 0:
        print("Creating 100 students and 500 grade records...")
        student_records = []
        grade_records = []

        for i in range(100):
            first_name = FIRST_NAMES[i % 20]
            last_name = LAST_NAMES[i // 20]
            name = f"{first_name} {last_name}"
            roll_no = 1001 + i
            department = DEPARTMENTS[i % len(DEPARTMENTS)]
            student_records.append((roll_no, name, department))

            for j, subject in enumerate(SUBJECTS):
                grade = GRADES[(i + j) % len(GRADES)]
                grade_records.append((roll_no, subject, grade))

        cursor.executemany(
            "INSERT INTO students (roll_no, name, department) VALUES (?, ?, ?)",
            student_records
        )
        cursor.executemany(
            "INSERT INTO grades (roll_no, subject, grade) VALUES (?, ?, ?)",
            grade_records
        )
        conn.commit()
        print("100 students and 500 grade records created.")
    else:
        print(f"Existing students loaded: {student_count}, Grades: {grade_count}")

    conn.close()


# ============================================================
# 4. DATABASE QUERY HELPERS
# ============================================================

def normalize_subject(value):
    if not value:
        return None
    aliases = {
        "ai": "Artificial Intelligence",
        "artificial intelligence": "Artificial Intelligence",
        "ml": "Machine Learning",
        "machine learning": "Machine Learning",
        "db": "Database",
        "database": "Database",
        "python": "Python",
        "network": "Computer Networks",
        "networks": "Computer Networks",
        "computer networks": "Computer Networks"
    }
    value = value.strip().lower()
    return aliases.get(value, value.title())


def normalize_department(value):
    if not value:
        return None
    aliases = {
        "se": "Software Engineering",
        "software engineering": "Software Engineering",
        "cs": "Computer Science",
        "computer science": "Computer Science",
        "it": "Information Technology",
        "information technology": "Information Technology",
        "ds": "Data Science",
        "data science": "Data Science"
    }
    value = value.strip().lower()
    return aliases.get(value, value.title())


def student_database_query(filters):
    conn = get_connection()
    query = """
        SELECT s.roll_no, s.name, s.department, g.subject, g.grade
        FROM students s
        INNER JOIN grades g ON s.roll_no = g.roll_no
        WHERE 1=1
    """
    params = []

    name = filters.get("name")
    roll_no = filters.get("roll_no")
    grade = filters.get("grade")
    subject = normalize_subject(filters.get("subject"))
    department = normalize_department(filters.get("department"))

    if name:
        query += " AND LOWER(s.name) LIKE LOWER(?)"
        params.append(f"%{name.strip()}%")
    if roll_no is not None:
        try:
            query += " AND s.roll_no = ?"
            params.append(int(roll_no))
        except (ValueError, TypeError):
            conn.close()
            return []
    if grade:
        query += " AND UPPER(g.grade) = UPPER(?)"
        params.append(grade.strip())
    if subject:
        query += " AND LOWER(g.subject) = LOWER(?)"
        params.append(subject)
    if department:
        query += " AND LOWER(s.department) = LOWER(?)"
        params.append(department)

    query += " ORDER BY s.roll_no, g.subject"
    results = conn.execute(query, params).fetchall()
    records = [dict(row) for row in results]
    conn.close()
    return records


def format_database_results(records):
    grouped = {}
    for record in records:
        roll_no = record["roll_no"]
        if roll_no not in grouped:
            grouped[roll_no] = {
                "roll_no": roll_no,
                "name": record["name"],
                "department": record["department"],
                "subjects": []
            }
        grouped[roll_no]["subjects"].append({
            "subject": record["subject"],
            "grade": record["grade"]
        })
    return list(grouped.values())


# ============================================================
# 5. LLAMAINDEX MCP AGENT (GOOGLE DRIVE + FREE CRAWLER)
# ============================================================

async def setup_mcp_agent():
    """
    Connects two separate MCP servers via LlamaIndex:
    1. Google Drive MCP (gdrive_mcp_server.py - List, Read, Create & Edit)
    2. Free Fetch Crawler MCP (mcp_server_fetch - Crawl websites)
    """
    print("\nConnecting MCP Servers (Google Drive + Free Web Crawler)...")

    gdrive_server_path = str(BASE_DIR / "gdrive_mcp_server.py")

    # 1. Google Drive MCP Client (Python FastMCP server)
    gdrive_client = BasicMCPClient(
        "python",
        args=[gdrive_server_path]
    )

    # 2. Free Web Crawler MCP Client (Official Python mcp-server-fetch)
    crawler_client = BasicMCPClient(
        "python",
        args=["-m", "mcp_server_fetch"]
    )

    gdrive_tool_spec = McpToolSpec(client=gdrive_client)
    crawler_tool_spec = McpToolSpec(client=crawler_client)

    gdrive_tools = await gdrive_tool_spec.to_tool_list_async()
    crawler_tools = await crawler_tool_spec.to_tool_list_async()

    all_mcp_tools = gdrive_tools + crawler_tools
    print(f"Loaded {len(gdrive_tools)} Google Drive tools & {len(crawler_tools)} Crawler tools.")
    print("Available MCP Tools:", [t.metadata.name for t in all_mcp_tools])

    llama_llm = GoogleGenAI(model=MODEL, api_key=GOOGLE_API_KEY)

    mcp_agent = FunctionAgent(
        tools=all_mcp_tools,
        llm=llama_llm,
        system_prompt=(
            "STRICT SCRIPT & LANGUAGE RULE: You MUST write ONLY in the English alphabet (Latin characters). "
            "Respond in clear English or Roman Urdu (written in English letters). "
            "NEVER use Devanagari (Hindi script) or Arabic/Urdu script under any circumstances.\n\n"
            "You are an intelligent assistant connected to the user's personal Google Drive "
            "and a Free Web Crawler via MCP tools.\n"
            "Tool Execution Rules:\n"
            "1. Use `gdrive_list_files` (with query='' to list all recent files) to view or search files in Google Drive.\n"
            "2. Use `gdrive_read_file` to read a file, `gdrive_create_file` to create a new file, and `gdrive_edit_file` to edit/update an existing file.\n"
            "3. When asked to crawl/scrape a website URL and save it to Google Drive:\n"
            "   - Step A: Call `fetch` with `url` and `max_length=15000` to extract the full webpage text.\n"
            "   - Step B: Immediately call `gdrive_create_file` with the requested `file_name` and pass the ENTIRE extracted text in `content` (do not skip or leave content empty).\n"
            "   - Step C: Confirm the exact file name, character count saved, and a short summary in English."
        )
    )

    return mcp_agent


# ============================================================
# 6. QUESTION CLASSIFICATION (ROUTER)
# ============================================================

def classify_question(question):
    prompt = f"""
You are an intelligent AI agent router.
Understand English and Roman Urdu questions.

Select one route:
- mcp_task
- database
- web
- general

MCP_TASK:
Use when the user wants to:
- Read, list, search, create, write, or edit/update a file in Google Drive.
- Crawl, scrape, or fetch a website/URL and save or store its data on Google Drive.

DATABASE:
Use for student names, roll numbers, grades, subjects and departments.

WEB:
Use for latest information, current news, recent events and general Google Search questions.

GENERAL:
Use for normal conversational questions.

Extract database filters (if route is database):
- name, roll_no, grade, subject, department

Return ONLY valid JSON:
{{
    "route": "mcp_task",
    "name": null,
    "roll_no": null,
    "grade": null,
    "subject": null,
    "department": null,
    "search_query": null
}}

User question:
{question}
"""

    response = llm.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    raw = response.text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Gemini returned invalid JSON.")

    data = json.loads(raw[start:end + 1])
    route = str(data.get("route", "general")).lower()

    if route not in ["mcp_task", "database", "web", "general"]:
        route = "general"

    return {
        "route": route,
        "name": data.get("name"),
        "roll_no": data.get("roll_no"),
        "grade": data.get("grade"),
        "subject": data.get("subject"),
        "department": data.get("department"),
        "search_query": data.get("search_query")
    }


# ============================================================
# 7. GOOGLE SEARCH USING SERPAPI CLIENT
# ============================================================

def google_search(search_query):
    print("\nSearching Google...")
    print("Search query:", search_query)
    try:
        results = search_client.search({
            "engine": "google",
            "q": search_query,
            "google_domain": "google.com",
            "gl": "us",
            "hl": "en",
            "lr": "lang_en",
            "num": 7
        })
        organic_results = results.get("organic_results", [])
        return [
            {
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "link": item.get("link", "")
            }
            for item in organic_results
        ]
    except Exception as error:
        print("Google Search Error:", error)
        return None


# ============================================================
# 8. GENERATE FINAL ANSWER (FOR DB, WEB & GENERAL)
# ============================================================

def generate_answer(question, context, route):
    if route == "database":
        if not context:
            return "No matching student records were found in the database."
        prompt = f"""
You are a professional student database assistant. Use ONLY the database records below.
ALWAYS answer in English (Latin alphabet only). Show name, roll number, department, and matching subjects/grades.
User question: {question}
Database records: {json.dumps(context, indent=2)}
"""
    elif route == "web":
        prompt = f"""
You are a professional Google Search research assistant. ALWAYS answer in English (Latin alphabet only).
Summarize the search results below and include source links.
User question: {question}
Google Search results: {json.dumps(context, indent=2, ensure_ascii=False)}
"""
    else:
        prompt = f"""
You are a helpful AI assistant. Understand English and Roman Urdu. Respond in English (Latin alphabet only).
User question: {question}
"""

    response = llm.models.generate_content(
        model=MODEL,
        contents=prompt
    )
    return response.text.strip()


# ============================================================
# 9. MAIN ASYNC AGENT LOOP
# ============================================================

async def run_agent():
    print("\n" + "=" * 65)
    print("AI AGENT - SEARCH + STUDENT DB + GOOGLE DRIVE & CRAWLER MCP")
    print("=" * 65)

    conn = get_connection()
    students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    grades = conn.execute("SELECT COUNT(*) FROM grades").fetchone()[0]
    conn.close()

    print(f"Database ready | Students: {students} | Grade Records: {grades}")

    # Initialize LlamaIndex MCP Agent (Google Drive + Free Crawler)
    try:
        mcp_agent = await setup_mcp_agent()
    except Exception as e:
        print(f"\n[Warning] MCP Servers failed to start: {e}")
        print("Make sure gdrive_mcp_server.py and gcp-oauth.keys.json are in the folder.")
        mcp_agent = None

    print("\nAvailable Features:")
    print("1. Google Drive: List, Read, Create & Edit Files (via MCP)")
    print("2. Free Web Crawler: Crawl any website & Save to Google Drive (via MCP)")
    print("3. Student Database Queries (SQLite)")
    print("4. Google Latest Information Search (SerpApi)")
    print("\nType 'exit' to close the agent.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit", "bye"]:
            print("\nAgent closed. Goodbye!")
            break

        if not question:
            continue

        try:
            print("\nAnalyzing question...")
            decision = classify_question(question)
            route = decision["route"]
            print("Selected Route:", route.upper())

            # ROUTE 1: MCP TASKS (Google Drive Create/Edit/Read + Crawler)
            if route == "mcp_task":
                if not mcp_agent:
                    print("MCP Agent is not initialized. Check your Google Drive OAuth setup.")
                    continue

                print("Executing MCP Workflow (Crawler / Google Drive)...")
                answer = None
                for attempt in range(1, 4):
                    try:
                        response = await mcp_agent.run(user_msg=question)
                        answer = str(response)
                        break
                    except Exception as mcp_err:
                        if "503" in str(mcp_err) or "UNAVAILABLE" in str(mcp_err):
                            print(f"Gemini server busy (503). Retrying ({attempt}/3) in 4 seconds...")
                            await asyncio.sleep(4)
                        else:
                            raise mcp_err

                if answer is None:
                    answer = "Gemini API is temporarily experiencing high demand (503). Please try your request again in a few seconds."

            # ROUTE 2: STUDENT DATABASE
            elif route == "database":
                filters = {
                    "name": decision["name"],
                    "roll_no": decision["roll_no"],
                    "grade": decision["grade"],
                    "subject": decision["subject"],
                    "department": decision["department"]
                }
                records = student_database_query(filters)
                context = format_database_results(records)
                answer = generate_answer(question, context, route)

            # ROUTE 3: GOOGLE SEARCH
            elif route == "web":
                search_query = decision.get("search_query") or question
                context = google_search(search_query)
                if not context:
                    print("No relevant Google results found.")
                    continue
                answer = generate_answer(question, context, route)

            # ROUTE 4: GENERAL CHAT
            else:
                answer = generate_answer(question, None, route)

            print("\n" + "=" * 65)
            print("AI AGENT ANSWER")
            print("=" * 65)
            print(answer)
            print("=" * 65)

        except Exception as error:
            print("\nAgent Error:", str(error))


# ============================================================
# 10. START PROGRAM
# ============================================================

if __name__ == "__main__":
    try:
        create_database()
        asyncio.run(run_agent())
    except Exception as error:
        print("\nPROGRAM ERROR:", str(error))
