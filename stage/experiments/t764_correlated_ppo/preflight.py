"""One pre-registered preparation action, preserving any actual failure."""
import traceback
import t764_common as C
import prepare
import diagnose_saved

if __name__=='__main__':
    try:
        prepare.plan()
        diagnose_saved.main()
        prepare.fixture()
    except BaseException:
        import time
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),native_launch=False))
        raise
