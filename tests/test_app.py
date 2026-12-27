import pytest
from streamlit.testing.v1 import AppTest

from portfolio import data

PAGES = ["Portfolio Overview", "Asset Analysis", "Efficient Frontier", "Portfolio Optimization", "CAPM Analysis",
         "Risk Analysis", "Historical Backtesting", "Model Comparison", "Sensitivity Analysis",
         "Mathematical Methodology"]


def open_app(monkeypatch):
    def no_internet(*args):
        raise ValueError("no internet in tests")

    monkeypatch.setattr(data, "load_data", no_internet)
    app = AppTest.from_file("../app.py", default_timeout=200).run()
    assert "Couldn't load the data" in app.error[0].value
    checkbox(app, "Use made-up data (works offline)").check()
    return app


def checkbox(app, label):
    return [c for c in app.checkbox if c.label == label][0]


@pytest.mark.parametrize("page", PAGES)
def test_page_opens(monkeypatch, page):
    app = open_app(monkeypatch)
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    assert not app.error


@pytest.mark.parametrize("page", ["Efficient Frontier", "Portfolio Optimization", "Sensitivity Analysis"])
def test_short_selling(monkeypatch, page):
    app = open_app(monkeypatch)
    app.sidebar.radio[0].set_value(page)
    checkbox(app, "Allow short selling").check().run()
    assert not app.exception
    assert not app.error


def test_too_few_stocks_for_the_cap(monkeypatch):
    app = open_app(monkeypatch)
    app.multiselect[0].set_value(["MSFT", "INTC", "VZ"]).run()      # 3 stocks at 25% can't reach 100%
    assert "can't add up to 100%" in app.error[0].value
