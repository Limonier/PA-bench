"""Independent recovery worker, with a durable exit record."""
import json
import os
import time
from pathlib import Path
import traceback

from run import OUT,save


if __name__=='__main__':
    launch=os.environ['MEGA150_LAUNCH_ID']
    lifecycle=OUT/'background_worker_status.json'
    save(lifecycle,dict(launch_id=launch,pid=os.getpid(),stage='running',started=time.time()))
    try:
        if os.environ.get('MEGA150_MODE')=='final':
            from retry_final import main
        else:
            from recover_dns import main
        main()
    except BaseException as e:
        save(lifecycle,dict(launch_id=launch,pid=os.getpid(),stage='failed',ended=time.time(),
                            error=type(e).__name__,message=str(e)[:250]))
        traceback.print_exc()
        raise
    else:
        save(lifecycle,dict(launch_id=launch,pid=os.getpid(),stage='complete',ended=time.time()))
