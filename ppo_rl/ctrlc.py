import ctypes, sys, time
k = ctypes.windll.kernel32
pid = int(sys.argv[1])
k.FreeConsole()
if not k.AttachConsole(pid):
    print("attach failed", ctypes.GetLastError()); sys.exit(1)
k.SetConsoleCtrlHandler(None, True)   # ignore it ourselves
k.GenerateConsoleCtrlEvent(0, 0)      # CTRL_C_EVENT to the whole console
time.sleep(2)
k.FreeConsole()
