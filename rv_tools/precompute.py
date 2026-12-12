import asyncio, json, sys, os
from playwright.async_api import async_playwright
RV = "/home/claude/ghp/rv"; route = json.load(open(f"{RV}/route_base.json")); N = len(route["frames"])
async def worker(b, idxs, res):
    pg = await b.new_page(); await pg.goto("file:///home/claude/road/rvwork/harness.html")
    for i in idxs:
        res[i] = await pg.evaluate("src => run(src)", f"file://{RV}/{route['frames'][i]['f']}")
        print("done", i, flush=True)
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--allow-file-access-from-files"]); res = {}
        await asyncio.gather(worker(b, range(0, N, 2), res), worker(b, range(1, N, 2), res))
        for i, fr in enumerate(route["frames"]): fr["p"] = res[i]
        json.dump(route, open(f"{RV}/route.json", "w"), ensure_ascii=False, separators=(",", ":")); print("ALL_DONE", flush=True)
asyncio.run(main())
