import pytest

from app.services.catalog import CatalogService


@pytest.fixture
async def catalog(tmp_path):
    service = CatalogService(str(tmp_path / "tools.sqlite"))
    await service.init()
    return service


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query,expected",
    [
        ("How much is a root canal?", "Root canal"),
        ("What does teeth whitening cost?", "Teeth whitening"),
        ("price of a dental crown", "Dental crown"),
        ("I need a routine cleaning", "Routine cleaning"),
        ("wisdom tooth", "Wisdom tooth consult"),
    ],
)
async def test_full_sentence_queries_find_the_service(catalog, query, expected):
    """Callers pass whole user sentences; the old LIKE over the raw string
    matched nothing at all."""
    results = await catalog.search(query, 5)
    assert results, f"no match for {query!r}"
    assert results[0]["name"] == expected


@pytest.mark.asyncio
async def test_returns_price_and_duration(catalog):
    top = (await catalog.search("root canal", 1))[0]
    assert top["price_usd"] == 260
    assert top["duration_minutes"] == 90


@pytest.mark.asyncio
async def test_category_match(catalog):
    names = {row["name"] for row in await catalog.search("restorative work", 5)}
    assert {"Composite filling", "Dental crown"} & names


@pytest.mark.asyncio
async def test_limit_is_respected(catalog):
    assert len(await catalog.search("dental", 2)) <= 2


@pytest.mark.asyncio
async def test_unrelated_query_returns_nothing(catalog):
    assert await catalog.search("helicopter parts", 5) == []
