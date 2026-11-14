"""parse_listings keeps the brand, size and original price Depop shows."""

import unittest

from search import parse_listings


def card(brand: str | None, size: str | None, prices: list[str]) -> str:
    brand_html = f'<p class="DwMxCG_brandName">{brand}</p>' if brand else ""
    size_html = (
        f'<p class="DwMxCG_sizeAttributeText">{size}</p>' if size else ""
    )
    price_html = "".join(f'<p class="wP4UMW_price">{p}</p>' for p in prices)
    return (
        '<li class="B382Gq_listItem">'
        '<a href="/products/x-1/" aria-label="Vintage Levi\'s 501 jeans">'
        '<img class="_mainImage_e5j9l_11" '
        'src="https://media-photos.depop.com/b1/1/2/P0.jpg"/></a>'
        f"{brand_html}{size_html}{price_html}</li>"
    )


class ParseListingsTest(unittest.TestCase):
    def test_keeps_brand_size_and_sale_prices(self):
        [item] = parse_listings(card("Levi's", "W32", ["$60.00", "$45.00"]))
        self.assertEqual(item["brand"], "Levi's")
        self.assertEqual(item["size"], "W32")
        self.assertEqual(item["price"], "$45.00")
        self.assertEqual(item["original_price"], "$60.00")

    def test_missing_fields_stay_empty(self):
        [item] = parse_listings(card(None, None, ["$20.00"]))
        self.assertEqual(item["brand"], "")
        self.assertEqual(item["size"], "")
        self.assertEqual(item["original_price"], "")
        self.assertEqual(item["price"], "$20.00")


if __name__ == "__main__":
    unittest.main()
