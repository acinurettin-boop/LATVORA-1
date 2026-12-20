import math
import numpy as np
import pytest
from rmf.trainer import repeated_time_lr_factor


@pytest.mark.parametrize("times,expected",[
    ([],1.), ([1,2,4],1.), ([1,1,2,2],math.sqrt(.5)), ([7]*40,.25)
])
def test_shared_issue_rate(times,expected):
    t=np.array(times,dtype=np.int64)
    assert repeated_time_lr_factor(t)==pytest.approx(expected)
    assert repeated_time_lr_factor(t[::-1])==pytest.approx(expected)
