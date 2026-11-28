import pytest

import lenticulum as lent


@pytest.fixture(scope="session")
def circle():
    return lent.circle_model()
