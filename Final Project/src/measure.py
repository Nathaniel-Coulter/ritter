from .statistics import *
def measure():
    import psutil,platform,threadpoolctl,time
    cpu=platform.processor()
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu=winreg.QueryValueEx(key,'ProcessorNameString')[0]
    start=time.perf_counter()
    benchmark()
    elapsed=time.perf_counter()-start
    memory=psutil.Process().memory_info()
    save(RES/'machine.json',dict(cpu=cpu,platform=platform.platform(),interpreter=platform.python_version(),
        blas=[(x['internal_api'],x['version'],x['num_threads']) for x in threadpoolctl.threadpool_info()],
        benchmark_seconds=elapsed,MiB=getattr(memory,'peak_wset',memory.rss)/2**20,peak=hasattr(memory,'peak_wset')))
if __name__=='__main__':
    initialize()
    measure()
