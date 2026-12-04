"""Day-count conventions against published reference values (ISDA 1998 paper
"EMU and Market Conventions", OpenGamma day-count guide) plus algebraic laws."""

from datetime import date, timedelta
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.daycount import DayCount, accrual_days, year_fraction

D = date


@pytest.mark.parametrize(
    "start,end,expected",
    [
        (D(2003, 11, 1), D(2004, 5, 1), 0.497724380567),  # 61/365 + 121/366
        (D(1999, 2, 1), D(1999, 7, 1), 0.410958904110),  # 150/365
        (D(2002, 8, 15), D(2003, 7, 15), 0.915068493151),  # 139/365 + 195/365
        (D(1999, 7, 30), D(2000, 1, 30), 0.503892506924),  # 155/365 + 29/366
        (D(2000, 1, 30), D(2000, 6, 30), 0.415300546448),  # 152/366
    ],
)
def test_act_act_isda_reference_values(start, end, expected):
    assert float(year_fraction(DayCount.ACT_ACT_ISDA, start, end)) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "start,end,ref_start,ref_end,freq,expected",
    [
        (D(2003, 11, 1), D(2004, 5, 1), D(2003, 11, 1), D(2004, 5, 1), 2, 0.5),
        (D(1999, 2, 1), D(1999, 7, 1), D(1998, 7, 1), D(1999, 7, 1), 1, 0.410958904110),  # short first stub
        (D(1999, 7, 30), D(2000, 1, 30), D(1999, 7, 30), D(2000, 1, 30), 2, 0.5),
    ],
)
def test_act_act_icma_reference_values(start, end, ref_start, ref_end, freq, expected):
    got = year_fraction(DayCount.ACT_ACT_ICMA, start, end, ref_start, ref_end, freq)
    assert float(got) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "dc,start,end,days",
    [
        (DayCount.THIRTY_360, D(2007, 1, 15), D(2007, 2, 15), 30),
        (DayCount.THIRTY_360, D(2007, 2, 28), D(2007, 3, 31), 33),  # D2=31 kept because D1 != 30/31
        (DayCount.THIRTY_E_360, D(2007, 2, 28), D(2007, 3, 31), 32),
        (DayCount.THIRTY_360, D(2007, 1, 31), D(2007, 3, 31), 60),
        (DayCount.THIRTY_E_360, D(2007, 1, 31), D(2007, 3, 31), 60),
        (DayCount.THIRTY_360, D(2007, 8, 31), D(2008, 2, 29), 179),
        (DayCount.THIRTY_360, D(2008, 2, 29), D(2008, 8, 31), 182),  # D1=29 so D2=31 kept
        (DayCount.THIRTY_E_360, D(2008, 2, 29), D(2008, 8, 31), 181),
    ],
)
def test_thirty_360_variants(dc, start, end, days):
    assert accrual_days(dc, start, end) == days
    assert year_fraction(dc, start, end) == Fraction(days, 360)


def test_act_fixed_conventions():
    s, e = D(2003, 11, 1), D(2004, 5, 1)
    assert year_fraction(DayCount.ACT_365F, s, e) == Fraction(182, 365)
    assert year_fraction(DayCount.ACT_360, s, e) == Fraction(182, 360)


def test_results_are_exact_rationals():
    assert isinstance(year_fraction(DayCount.ACT_ACT_ISDA, D(2003, 11, 1), D(2004, 5, 1)), Fraction)


def test_zero_length_is_zero_for_all_conventions():
    for dc in DayCount:
        assert year_fraction(dc, D(2020, 2, 29), D(2020, 2, 29), D(2020, 2, 29), D(2020, 8, 29), 2) == 0


def test_end_before_start_rejected():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_360, D(2020, 1, 2), D(2020, 1, 1))


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, D(2020, 1, 1), D(2020, 3, 1))
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, D(2020, 1, 1), D(2020, 3, 1), D(2020, 1, 1), D(2020, 1, 1), 2)


dates = st.dates(min_value=D(1950, 1, 1), max_value=D(2150, 12, 31))


@given(dates, st.integers(0, 20000), st.sampled_from(list(DayCount)))
def test_year_fraction_non_negative(start, days, dc):
    end = start + timedelta(days=days)
    yf = year_fraction(dc, start, end, start, start + timedelta(days=days + 1), 2)
    assert yf >= 0


@given(dates, st.integers(0, 5000), st.integers(0, 5000),
       st.sampled_from([DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA]))
def test_actual_conventions_are_exactly_additive(a, d1, d2, dc):
    b = a + timedelta(days=d1)
    c = b + timedelta(days=d2)
    assert year_fraction(dc, a, b) + year_fraction(dc, b, c) == year_fraction(dc, a, c)


@given(st.integers(1950, 2150))
def test_isda_full_calendar_year_is_one(year):
    assert year_fraction(DayCount.ACT_ACT_ISDA, D(year, 1, 1), D(year + 1, 1, 1)) == 1
