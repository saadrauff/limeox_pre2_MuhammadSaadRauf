import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

# Load API key from .env
load_dotenv()

# 1. Initialize Gemini Model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# Helper function to extract clean text from response
def extract_text(content) -> str:
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)

# 2. Define the Workflow State
class TaskState(TypedDict):
    title: str
    description: str
    introduction: str
    content: str
    conclusion: str

# 3. Define the 3 Steps (Nodes)
def step_1_introduction(state: TaskState) -> dict:
    prompt = (
        f"You are writing a structured document for the following task.\n"
        f"Title: {state['title']}\n"
        f"Description: {state['description']}\n\n"
        f"Write ONLY the **Introduction** section (1-2 clear paragraphs). Do not include other headings."
    )
    response = llm.invoke(prompt)
    return {"introduction": extract_text(response.content)}

def step_2_content(state: TaskState) -> dict:
    prompt = (
        f"Based on the task and the introduction below, write ONLY the main **Content** section.\n"
        f"Title: {state['title']}\n"
        f"Description: {state['description']}\n"
        f"Introduction:\n{state['introduction']}\n\n"
        f"Provide detailed, actionable body content (use bullet points or sub-points if helpful). Do not include Introduction or Conclusion headings."
    )
    response = llm.invoke(prompt)
    return {"content": extract_text(response.content)}

def step_3_conclusion(state: TaskState) -> dict:
    prompt = (
        f"Based on the task, introduction, and content below, write ONLY the **Conclusion** section.\n"
        f"Title: {state['title']}\n"
        f"Introduction:\n{state['introduction']}\n"
        f"Content:\n{state['content']}\n\n"
        f"Summarize the key takeaways concisely in 1 paragraph. Do not include other headings."
    )
    response = llm.invoke(prompt)
    return {"conclusion": extract_text(response.content)}

# 4. Build the LangGraph StateGraph
workflow = StateGraph(TaskState)

# Add nodes
workflow.add_node("introduction_node", step_1_introduction)
workflow.add_node("content_node", step_2_content)
workflow.add_node("conclusion_node", step_3_conclusion)

# Connect edges sequentially: START -> Intro -> Content -> Conclusion -> END
workflow.add_edge(START, "introduction_node")
workflow.add_edge("introduction_node", "content_node")
workflow.add_edge("content_node", "conclusion_node")
workflow.add_edge("conclusion_node", END)

# Compile the graph
app = workflow.compile()

# 5. Run the Workflow in a Continuous Loop
if __name__ == "__main__":
    print("LangGraph 3-Step Workflow Ready! (Type 'exit' at any prompt to quit)\n")

    while True:
        task_title = input("Enter Task Title (or 'exit' to quit): ").strip()
        if task_title.lower() in ("exit", "quit"):
            print("Exiting workflow. Goodbye!")
            break

        if not task_title:
            print("Title cannot be empty. Please try again.\n")
            continue

        task_desc = input("Enter Task Description (or 'exit' to quit): ").strip()
        if task_desc.lower() in ("exit", "quit"):
            print("Exiting workflow. Goodbye!")
            break

        initial_state = {
            "title": task_title,
            "description": task_desc,
            "introduction": "",
            "content": "",
            "conclusion": ""
        }

        print("\nRunning 3-step LangGraph workflow...\n")
        final_state = app.invoke(initial_state)

        print("=" * 60)
        print(f"## Introduction\n{final_state['introduction']}\n")
        print(f"## Content\n{final_state['content']}\n")
        print(f"## Conclusion\n{final_state['conclusion']}\n")
        print("=" * 60 + "\n")
