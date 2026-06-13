import re

with open('agent.py', encoding='utf-8') as f:
    c = f.read()

# Replace the run_batch function - find it and swap client
old = '''async def run_batch(inputs: list[str], api_key: str) -> list[str]:
    if not api_key: return ["unknown"] * len(inputs)
    from ironaai import IronaAI
    irona = IronaAI()
    semaphore = asyncio.Semaphore(CONCURRENT_REQUESTS)
    async def _call(inp: str) -> str:
        async with httpx.AsyncClient(follow_redirects=True) as http:
            context = await _ddg_fetch(inp, http)
        user_msg = (context + inp) if context else inp
        async with semaphore:
            response = await asyncio.to_thread(irona.completion, messages=[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":user_msg}], model=MODEL)
            return (response.choices[0].message.content or "").strip()
    return list(await asyncio.gather(*(_call(inp) for inp in inputs)))'''

new = '''async def run_batch(inputs: list[str], api_key: str) -> list[str]:
    if not api_key: return ["unknown"] * len(inputs)
    from ironaai import IronaAI
    irona = IronaAI()
    semaphore = asyncio.Semaphore(CONCURRENT_REQUESTS)
    async def _call(inp: str) -> str:
        async with httpx.AsyncClient(follow_redirects=True) as http:
            context = await _ddg_fetch(inp, http)
        user_msg = (context + inp) if context else inp
        async with semaphore:
            response = await asyncio.to_thread(irona.completion, messages=[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":user_msg}], model=MODEL)
            return (response.choices[0].message.content or "").strip()
    return list(await asyncio.gather(*(_call(inp) for inp in inputs)))'''

if old in c:
    c = c.replace(old, new)
    with open('agent.py', 'w', encoding='utf-8') as f:
        f.write(c)
    print("Done - ironaai client installed")
else:
    print("Pattern not found - showing current run_batch:")
    for i, line in enumerate(c.split('\n')):
        if 'run_batch' in line or 'AsyncOpenAI' in line or 'ironaai' in line:
            print(f"  L{i+1}: {line}")