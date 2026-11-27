def heading_1(text: str):
    return f"# {text}"


def listing(texts: list[str]):
    return "\n".join([f"- {txt}" for txt in texts])


def table_columns(*cols):
    columns = " | ".join(cols)
    return f"| {columns} |"


def table_divider(columns: int):
    if columns is None:
        return ""
    divider = "| :--- " * columns
    return f"{divider} |"


def markdown_cell(value: str | int | float | None) -> str:
    if value is None:
        return "None"
    return str(value).replace("|", r"\|").replace("\n", "<br>")

def table_cell(title: str | None = None, value: str | int | float | None = None) -> str:
    cell_content = str(value).replace("|", r"\|").replace("\n", "<br>")
    if not title:
        return f"| {cell_content} |"
    return f"| {title} | {cell_content} |"
