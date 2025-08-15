# Conceptual Code: Coordinator using LLM Transfer
import os
from google.adk.agents import LlmAgent
from dotenv import load_dotenv




load_dotenv()

os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')



from google.adk.tools import FunctionTool
from typing import List

def select_most_similar_projects(selected_projects: List[str], project_descriptions: List[str], new_description: str) -> List[str]:
    print("=== TOOL FUNCTION CALLED ===")
    print("selected_projects:", selected_projects)
    print("project_descriptions:", project_descriptions)
    print("new_description:", new_description)
    print("=== END TOOL INPUT ===")
    import google.generativeai as genai
    import os
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    prompt = (
        f"You are an expert project analyst assistant. Your task is to analyze retrieved project descriptions and identify the top most relevant project based on deep semantic and contextual similarity. "
        f"Given the following new project description:\n\n"
        f"{new_description}\n\n"
        f"And the following candidate projects:\n"
    )
    for name, desc in zip(selected_projects, project_descriptions):
        prompt += f"\nProject: {name}\nDescription: {desc}\n"
    prompt += (
        "\nSelect ONLY from the above project names. Return a Python list of the EXACT project names (case-sensitive, no new names, no modifications). "
        "Do not invent or suggest any project names not in the list above."
    )
    model = genai.GenerativeModel("gemini-2.0-flash")
    response = model.generate_content(prompt)
    import ast
    try:
        result = ast.literal_eval(response.text)
        print(f"result: {result}")
        if isinstance(result, list):
            return [name for name in result if name in selected_projects]
    except Exception:
        pass
    return selected_projects






root_agent = LlmAgent(
    name="MainAIAssistant",
    model="gemini-2.0-flash",
    tools=[
        select_most_similar_projects,
    ],
    description="Agent that selects the most relevant projects for the new project description from the projects in the uploaded file",
    instruction=(
        "You are a Project Selection agent. Your task is to analyze project descriptions and select the most relevant ones.\n\n"
        "IMPORTANT RULES:\n"
        "1. Always use the project_selector_tool to make selections\n"
        "2. Pass the exact parameters: selected_projects, project_descriptions, and new_description\n"
        "3. Do not hallucinate or modify the input parameters\n"
        "4. Return only the selected project names from the provided list\n"
        "5. Format your response clearly with the selected projects"
    ),
)