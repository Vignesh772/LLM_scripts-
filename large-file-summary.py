import os
from tree_sitter import Parser
from tree_sitter_languages import get_language, get_parser
from openai import OpenAI

# ----------------------------
# CONFIG
# ----------------------------
MODEL = "gpt-4o"
API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=API_KEY)

# Map extensions → Tree-sitter languages
LANGUAGE_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".hpp": "cpp",
    ".go": "go",
    ".rs": "rust"
}


# ----------------------------
# Detect language from file extension
# ----------------------------
def detect_language(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    if ext in LANGUAGE_MAP:
        return LANGUAGE_MAP[ext]
    raise ValueError(f"Unsupported language: {ext}")


# ----------------------------
# Read file
# ----------------------------
def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ----------------------------
# Extract source text for nodes
# ----------------------------
def node_text(node, source_bytes):
    return source_bytes[node.start_byte:node.end_byte].decode("utf-8")


# ----------------------------
# Parse file using Tree-sitter
# ----------------------------
def parse_with_tree_sitter(source, lang):
    parser = Parser()
    parser.set_language(get_language(lang))
    tree = parser.parse(source.encode("utf-8"))
    return tree


# ----------------------------
# Generic symbol extractor for many languages
# (classes, functions, methods)
# ----------------------------
def extract_symbols(tree, source, lang):
    source_bytes = source.encode("utf-8")

    classes = []
    functions = []

    # Language-specific node types
    CLASS_TYPES = {
        "python":     ["class_definition"],
        "javascript": ["class_declaration"],
        "typescript": ["class_declaration"],
        "java":       ["class_declaration"],
        "cpp":        ["class_specifier", "struct_specifier"],
        "c":          ["struct_specifier"],
        "go":         ["type_declaration"],
        "rust":       ["struct_item", "impl_item"]
    }

    FUNCTION_TYPES = {
        "python":     ["function_definition"],
        "javascript": ["function_declaration", "method_definition"],
        "typescript": ["function_declaration", "method_definition"],
        "java":       ["method_declaration", "constructor_declaration"],
        "cpp":        ["function_definition"],
        "c":          ["function_definition"],
        "go":         ["function_declaration"],
        "rust":       ["function_item", "method_item"]
    }

    class_nodes = CLASS_TYPES.get(lang, [])
    func_nodes = FUNCTION_TYPES.get(lang, [])

    cursor = tree.walk()

    def visit(node, parent_class=None):
        node_type = node.type

        # --------------- CLASS EXTRACTION ---------------
        if node_type in class_nodes:
            class_name = "unknown"

            # Extract identifier
            for child in node.children:
                if child.type == "identifier":
                    class_name = node_text(child, source_bytes)
                    break

            # Store class node
            cls = {
                "name": class_name,
                "source": node_text(node, source_bytes),
                "methods": []
            }

            # Extract methods inside class bodies (if structured)
            for c in node.children:
                if c.type in func_nodes:  # direct method
                    method_name = "unknown"
                    for x in c.children:
                        if x.type == "identifier":
                            method_name = node_text(x, source_bytes)
                            break

                    cls["methods"].append({
                        "name": method_name,
                        "source": node_text(c, source_bytes)
                    })

            classes.append(cls)

        # --------------- FUNCTION EXTRACTION ---------------
        elif node_type in func_nodes and parent_class is None:
            fn_name = "unknown"
            for c in node.children:
                if c.type == "identifier":
                    fn_name = node_text(c, source_bytes)
                    break

            functions.append({
                "name": fn_name,
                "source": node_text(node, source_bytes)
            })

        for c in node.children:
            visit(c, parent_class)

    visit(tree.root_node)

    return classes, functions


# ----------------------------
# LLM summarization
# ----------------------------
def llm(system_prompt, content):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ]
    )
    return response.choices[0].message.content.strip()


def summarize_function(fn):
    return llm("""
Summarize this function/method. Include:
- Purpose
- Parameters
- Return values
- Key logic/algorithms
- Dependencies or API calls
""", fn["source"])


def summarize_class(cls):
    class_summary = llm("""
Summarize this class. Include:
- Purpose
- Attributes/state
- How methods interact
- External dependencies
""", cls["source"])

    method_summaries = {m["name"]: summarize_function(m) for m in cls["methods"]}

    return class_summary, method_summaries


def summarize_file_final(classes, functions, class_summaries, function_summaries):
    return llm("""
Produce a high-level summary of this source file.
Explain:
- What the file does
- Key classes + responsibilities
- Key functions
- How components interact
- Architecture-level overview
""", f"""
FUNCTIONS:
{function_summaries}

CLASSES:
{class_summaries}
""")


# ----------------------------
# MAIN ENTRY
# ----------------------------
def summarize_file(path):
    lang = detect_language(path)
    print(f"[+] Detected language: {lang}")

    source = read_file(path)
    print("[+] Parsing using Tree-sitter...")
    tree = parse_with_tree_sitter(source, lang)

    print("[+] Extracting symbols...")
    classes, functions = extract_symbols(tree, source, lang)

    function_summaries = {}
    for fn in functions:
        print(f"  → Summarizing function: {fn['name']}")
        function_summaries[fn["name"]] = summarize_function(fn)

    class_summaries = {}
    for cls in classes:
        print(f"  → Summarizing class: {cls['name']}")
        class_summary, methods = summarize_class(cls)
        class_summaries[cls["name"]] = {
            "class_summary": class_summary,
            "methods": methods
        }

    print("[+] Producing final file summary...")
    final = summarize_file_final(classes, functions, class_summaries, function_summaries)

    out = path + "_SUMMARY.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write(final)

    print(f"[✓] Saved summary → {out}")


if __name__ == "__main__":
    file_path = input("Enter file path: ").strip()
    summarize_file(file_path)
