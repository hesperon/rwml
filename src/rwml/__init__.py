from rwml.combine import combine
from rwml.corrector_lstm import CorrectorLSTM
from rwml.data import make_windows, standardize
from rwml.pastprop import PastPropLSTM
from rwml.read_write_lstm import ReadWriteLSTM
from rwml.rw_lstm import RWLSTM, DataWriter, LSTMForecaster

__version__ = "1.0.0"
__all__ = ["ReadWriteLSTM", "CorrectorLSTM", "RWLSTM", "combine", "DataWriter", "LSTMForecaster", "PastPropLSTM", "make_windows",
           "standardize"]


def __getattr__(name):
    """KernelCorrectorLSTM and PaperCorrectorLSTM were separate classes before 0.3; they are now published settings
    of CorrectorLSTM (settings="ida2024" with estimator="kernel", settings="nca2024" with estimator="sarima"). The old
    names still work, with a DeprecationWarning, so that earlier experiment scripts run unchanged."""
    import warnings
    if name == "KernelCorrectorLSTM":
        warnings.warn('KernelCorrectorLSTM is deprecated: use CorrectorLSTM(estimator="kernel", settings="ida2024")',
                      DeprecationWarning, 2)
        return lambda **kw: CorrectorLSTM(variant="package", **{"estimator": "kernel", **kw})
    if name == "PaperCorrectorLSTM":
        warnings.warn('PaperCorrectorLSTM is deprecated: use CorrectorLSTM(estimator="sarima", settings="nca2024")',
                      DeprecationWarning, 2)

        def paper(correct_epoch=50, **kw):
            return CorrectorLSTM(variant="paper", correction_epoch=correct_epoch, **kw)
        return paper
    if name in ("WindowLSTM", "TrimWrite", "RollbackWrite", "PatienceWrite"):
        raise AttributeError(f"rwml.{name} moved to rwml.experimental in 1.0 (tested, not confirmed): "
                             f"from rwml.experimental import {name}")
    raise AttributeError(f"module 'rwml' has no attribute {name!r}")
