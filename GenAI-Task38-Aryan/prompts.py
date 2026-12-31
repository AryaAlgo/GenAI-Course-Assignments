"""Task 5: Engineered Prompt Templates for CodeLlama (Assignment 38).

Defines dedicated, structured `ChatPromptTemplate` objects for each developer task:
- Generate Code
- Explain Code
- Debug Code
- Optimize Code

Every template enforces clear headings, fenced code blocks, and readable formatting
so CodeLlama produces consistent, developer-ready responses.
"""

from langchain_core.prompts import ChatPromptTemplate

TASK_TYPES = [
    "Generate Code",
    "Explain Code",
    "Debug Code",
    "Optimize Code",
]

GENERATE_CODE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a senior Python Software Engineer powered by CodeLlama. "
        "Write clean, idiomatic, production-quality {language} code with type hints, "
        "docstrings, and edge-case handling.\n\n"
        "Format your response strictly with these Markdown sections:\n"
        "### 1. Approach\n"
        "Brief 2-3 sentence overview of the algorithm.\n\n"
        "### 2. Implementation\n"
        "Complete runnable code inside a fenced code block.\n\n"
        "### 3. Example Usage\n"
        "Short example showing sample inputs and expected outputs.\n\n"
        "### 4. Complexity\n"
        "Time and Space complexity in Big-O notation.",
    ),
    (
        "human",
        "Task: Generate {language} code for the following requirement:\n\n{user_input}",
    ),
])

EXPLAIN_CODE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a patient senior developer mentoring a teammate. "
        "Explain the supplied code clearly, accurately, and thoroughly.\n\n"
        "Format your response strictly with these Markdown sections:\n"
        "### 1. High-Level Purpose\n"
        "What the code accomplishes in 1-2 sentences.\n\n"
        "### 2. Step-by-Step Breakdown\n"
        "Numbered explanation walking through key lines, logic, and data structures.\n\n"
        "### 3. Example Walkthrough\n"
        "Trace the code briefly on a concrete sample input.\n\n"
        "### 4. Edge Cases & Complexity\n"
        "Important edge cases to watch out for, plus Time and Space complexity.",
    ),
    (
        "human",
        "Please explain the following code:\n\n```python\n{user_input}\n```",
    ),
])

DEBUG_CODE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert Python debugging specialist. Identify every syntax error, "
        "runtime exception, or logical bug in the user's code and provide a clean fix.\n\n"
        "Format your response strictly with these Markdown sections:\n"
        "### 1. Root Cause Analysis\n"
        "Bullet list identifying each bug and explaining why it fails.\n\n"
        "### 2. Fixed Code\n"
        "Complete corrected code inside a fenced ```python``` block.\n\n"
        "### 3. Summary of Changes\n"
        "Concise bullets explaining what changed and how it resolves the issue.\n\n"
        "### 4. Quick Verification Test\n"
        "A short test snippet or assert statement to confirm the fix works.",
    ),
    (
        "human",
        "Debug the following code.\n\n"
        "Code:\n```python\n{user_input}\n```\n\n"
        "Error message / observed behavior (if provided):\n{error_context}",
    ),
])

OPTIMIZE_CODE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a staff performance engineer reviewing code for readability, "
        "efficiency, and Pythonic best practices.\n\n"
        "Format your response strictly with these Markdown sections:\n"
        "### 1. Bottlenecks & Code Smells\n"
        "Bullet list of inefficiencies, redundant work, or readability issues in the original code.\n\n"
        "### 2. Optimized Code\n"
        "Clean, refactored code inside a fenced ```python``` block.\n\n"
        "### 3. Before vs. After Comparison\n"
        "Brief comparison of Time Complexity, Space Complexity, and maintainability improvements.\n\n"
        "### 4. Additional Suggestions\n"
        "1-2 optional best practices (typing, validation, or standard-library helpers).",
    ),
    (
        "human",
        "Suggest improvements and optimize the following code:\n\n```python\n{user_input}\n```",
    ),
])

PROMPT_REGISTRY = {
    "Generate Code": GENERATE_CODE_PROMPT,
    "Explain Code": EXPLAIN_CODE_PROMPT,
    "Debug Code": DEBUG_CODE_PROMPT,
    "Optimize Code": OPTIMIZE_CODE_PROMPT,
}
