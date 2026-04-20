from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assistant_ext.config import ExtensionSettings
from assistant_ext.rag import Retriever


async def main() -> None:
    settings = ExtensionSettings.from_base_dir(ROOT)
    retriever = Retriever(settings)
    chunks = await retriever.rebuild()
    print(f"Indexed {chunks} chunks from {settings.documents_dir}")


if __name__ == "__main__":
    asyncio.run(main())
