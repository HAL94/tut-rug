from dataclasses import dataclass


@dataclass
class DataSource:
    file_name: str
    source_url: str
    category: str
    department: str
