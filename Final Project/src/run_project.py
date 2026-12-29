"""Local reconstruction. All build products stay inside the extraction parent."""
from src.paths import *
import time,argparse,subprocess,threading,platform,traceback
def main():
    initialize()
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',type=Path)
    ap.add_argument('--workers',type=int,default=6)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--render-only',action='store_true')
    mode.add_argument('--tests-only',action='store_true')
    arg=ap.parse_args()
    if not (arg.tests_only or arg.render_only or arg.data_root):ap.error('Set --data-root')
    start=time.perf_counter()
    import psutil,threadpoolctl
    proc=psutil.Process()
    record=dict(cpu=platform.processor(),os=platform.platform(),python=platform.python_version(),
                ram_GiB=psutil.virtual_memory().total/2**30,rss_GiB=0.,stages={},exit=1)
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            record['cpu']=winreg.QueryValueEx(key,'ProcessorNameString')[0]
    def sample():
        while True:
            try:
                value=sum(x.memory_info().rss for x in [proc]+proc.children(recursive=True))
                record['rss_GiB']=max(record['rss_GiB'],value/2**30)
            except psutil.Error:pass
            time.sleep(.4)
    threading.Thread(target=sample,daemon=True).start()
    def stage(fn,*args):
        print('Starting',fn.__name__,flush=True)
        t=time.perf_counter()
        fn(*args)
        record['stages'][fn.__name__]=time.perf_counter()-t
        print(fn.__name__,round(record['stages'][fn.__name__],2),'s',flush=True)
    def tests():
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],cwd=target(ROOT),check=True)
    tag='tests' if arg.tests_only else 'render' if arg.render_only else 'build'
    try:
        if not arg.tests_only:
            from src.models import train
            from src.statistics import prepare,books,execute,summarize,benchmark
            from src.event import probe

            record['blas']=threadpoolctl.threadpool_info()
            if not arg.render_only:
                data=arg.data_root.resolve(strict=True)
                assert data!=ROOT and not data.is_relative_to(ROOT) and not data.is_relative_to(WORK)
                stage(prepare,data,min(4,arg.workers))
                stage(train,arg.workers)
                from src.importance import explain
                stage(explain,arg.workers)
                def time_solves():
                    subprocess.run([sys.executable,'-B','-m','src.measure'],cwd=target(ROOT),check=True)
                stage(time_solves)
                stage(probe,data)
                stage(books,min(arg.workers,5))
                stage(execute)
                stage(summarize)
            from src.decision import generate
            stage(generate)
            from src.notebook import build_notebook
            stage(build_notebook,WORK/'tmp')
            from src.paper import article
            stage(article)
        stage(tests)
        record['exit']=0
    finally:
        record['seconds']=time.perf_counter()-start
        save(AUDIT/(tag+'.json'),record)
        print('Elapsed',round(record['seconds'],2),'s. Sampled process tree peak',round(record['rss_GiB'],2),'GiB')
if __name__=='__main__':main()
