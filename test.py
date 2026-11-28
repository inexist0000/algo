import json
from elevator import collective, minmax, simulate, total_wait

with open("requests.json", encoding="utf-8") as f:
    config = json.load(f)

result = simulate(config, collective)

for i, ((_, source, destination), elapsed) in enumerate(
    zip(config["requests"], result.elapsed), start=1
):
    print(f"승객 {i}: {source}층 → {destination}층 ({elapsed}초 소요)")

for i, commands in enumerate(result.commands, start=1):
    print(f"엘리베이터 {i}: {' '.join(commands)}")

print(f"총 대기 시간: {total_wait(result)}초")
print(f"가장 긴 대기: {minmax(result)}초")