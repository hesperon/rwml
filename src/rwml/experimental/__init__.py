"""Experimental read-write styles: tested, not confirmed, no claim.

The window writes (``WindowLSTM`` with ``TrimWrite``, ``RollbackWrite`` or ``PatienceWrite``) were the first read-write
styles of rwml. In the pre-registered tests (docs/protocol/rw_lstm.md, addenda 4, 6 and 8) Rollback failed Stage B and
Patience failed Stage A; the confirmed trimming method is ``RWLSTM()`` (read="residual", write="weight"). They are
kept here, with their tests, for research use only.
"""
from rwml.experimental.window_writes import PatienceWrite, RollbackWrite, TrimWrite, WindowLSTM

__all__ = ["WindowLSTM", "TrimWrite", "RollbackWrite", "PatienceWrite"]
