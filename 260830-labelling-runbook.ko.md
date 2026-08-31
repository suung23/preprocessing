# 260830 라벨링 GUI 실행 runbook

이 문서 하나만 보고 **데이터가 하나도 없는 PC에서** 260830 충수절제술 라벨링
GUI를 띄우는 것이 목표입니다. 순서대로 실행하고, 각 단계의 **확인** 숫자가
문서와 다르면 멈추고 그 단계의 *어긋났을 때* 항목을 읽으세요.

작업 대상은 **phase 경계 검수**와 **상수 적합** 두 가지이고, 둘 다 GUI 안에서
합니다. CLI는 최초 1회 배치(0~4단계)에만 씁니다.

---

## 0. 이 세션이 무엇인가

2026-08-30 in-vivo 토끼 충수절제술, 1,012 에피소드 녹화. 라벨은 **4 phase,
event 없음**, 한 방향으로만 진행합니다.

```
grasper_approach -> appendix_lift -> cut_approach -> appendix_cut
                 (1)              (2)             (3)
```

| 경계 | 시작하는 phase | 근거 채널 |
| --- | --- | --- |
| (1) | `appendix_lift` | 그래스퍼 `grip` 하강 |
| (2) | `cut_approach` | 커터 `grip` 상승 |
| (3) | `appendix_cut` | `Energy/event/` — 전기소작 페달 ON |

`grasper_approach`는 항상 frame 0에서 시작하므로 **에피소드당 찍을 숫자는 최대
3개**입니다.

> **260712와 섞지 마세요.** `label_steps_v3.py`는 260712 전용(5 phase + event
> 3개)입니다. 이 세션에는 `label_steps_260830.py`를 쓰고, 공용 도구
> (`manual_labels.py`, `label_ui.py`)에는 **반드시 `--taxonomy 260830`** 을
> 붙이세요. 빼면 조용히 260712 규칙으로 돕니다.

---

## 1. 필요한 것

| | |
| --- | --- |
| Python | 3.11 이상 |
| 패키지 | **`numpy`, `h5py` 둘뿐** |
| ffmpeg | **불필요** — 이 세션 영상은 브라우저가 그대로 재생합니다 |
| 설치 | **불필요** — 레포 루트에서 스크립트를 직접 실행합니다 |
| 디스크 | 약 60 GB (영상 58 GB + 나머지 1.2 GB) |

```bash
python3 -c "import numpy, h5py; print('ok')"
# 없으면:  pip install numpy h5py
```

`pyproject.toml`은 `pandas`/`scipy`/`pyarrow`도 적고 있지만 그건 파이프라인
뒷단(`to_lerobot`, `label_substeps`)용이고, **라벨링과 GUI에는 필요 없습니다.**

---

## 2. 레포

```bash
git clone <이 레포> rosota-preprocessing
cd rosota-preprocessing
```

이후 모든 명령은 **레포 루트에서** 실행합니다.

### 반드시 있어야 하는 파일

```bash
ls -l data/step_labels/260830_boards.json
```

**이 파일이 없으면 여기서 멈추세요.** 어느 보드가 그래스퍼이고 어느 것이
커터인지를 구간별로 적어둔 표이고, **데이터에서 다시 만들 수 없습니다** —
수집 보고서에 없는 정보라 술기 순서로 도출한 뒤 영상으로 확인한 값입니다.
보드가 세션 중 팔을 옮겨 다녔기 때문에(`board-10-l1x`는 S3/S5에서 커터, S10에서
그래스퍼) 추측으로 채우면 두 경계가 통째로 뒤바뀝니다.

없다면 커밋이 안 된 것입니다. 이 파일을 만든 PC에서 복사해 오세요.

나머지(`260830_excluded.json`, `260830_step_labels.jsonl`)는 4단계에서 다시
만들어지므로 없어도 됩니다.

---

## 3. 데이터 받기

NAS 원본:

```
/PhysicalAI/surgilogger_collected_datas/appendectomy_invivo/260830/
├── MCU/       1,009 폴더   1.07 GB
├── Camera/    2,018 파일   약 81 GB
├── Energy/    1,010 파일   26 MB
└── 260830_invivo_appendectomy_report.md
```

zip으로 받는 경우 `Camera.zip` / `MCU.zip` / `Energy.zip` 세 개입니다.

**세션 폴더 이름이 중요합니다.** 코드가 `surgilogger_collected_data_260830_*`
글롭으로 찾으므로 아래 배치를 정확히 지키세요:

```bash
export R=/data/rabbit_data/surgilogger_collected_data_260830_rabbit
mkdir -p "$R"
unzip -q MCU.zip    -d "$R"
unzip -q Energy.zip -d "$R"
```

영상은 **긴 녹화 4개를 빼고** 풀면 23 GB를 아낍니다. 이 4개는 수술이 아니라
토끼 준비 과정이라 어차피 제외 대상입니다:

```bash
unzip -q Camera.zip -d "$R" \
  -x "Camera/episode_cam2_20260830_133550.*" \
     "Camera/episode_cam2_20260830_153043.*" \
     "Camera/episode_cam2_20260830_145956.*" \
     "Camera/episode_cam2_20260830_175450.*"
```

최종 배치:

```
$R/
├── Camera/   episode_cam2_20260830_<HHMMSS>.mp4 + .h5
├── MCU/      episode_20260830_<HHMMSS>/{<board>.h5, <board>.h5, session.json}
└── Energy/   episode_energy_20260830_<HHMMSS>.h5
```

**확인**

```bash
ls "$R"                      # Camera  Energy  MCU
ls "$R/MCU"    | wc -l       # 1012
ls "$R/Energy" | wc -l       # 1013
ls "$R/Camera" | wc -l       # 2014   (4개 뺐을 때)
```

*어긋났을 때* — MCU가 1,009라면 보고서가 정리한 뒤의 사본입니다. 그래도
동작합니다(제외 스크립트가 없는 에피소드를 그냥 건너뜁니다). Camera가 2,022라면
긴 녹화 4개를 안 뺀 것이고, 이것도 동작합니다.

---

## 4. 배치 2단계 (최초 1회)

### 4.1 쓸 수 있는 에피소드 정하기

```bash
python3 build_exclusions_260830.py --root "$R"
```

**확인** — 이 표가 그대로 나와야 합니다:

```
recorded                       1012
  - outside_abdomen               3
  - rabbit_prep                   7
  - uwb                          11
  - quality                      69
  - no_cautery                   47
  - grip_unrecoverable            3
usable                          882
  needing a hand mark           153
      boundary_1_lift           142
      boundary_1_lift+boundary_2_cut_approach      1
      boundary_2_cut_approach     10
```

`data/step_labels/260830_excluded.json`이 생깁니다.

*어긋났을 때* — `usable`이 0에 가까우면 `$R` 경로가 틀렸거나 폴더 이름이
`surgilogger_collected_data_260830_*` 형태가 아닙니다.

### 4.2 4 phase 도출

```bash
python3 label_steps_260830.py --root "$R" \
    --out data/step_labels/260830_step_labels.jsonl
```

**확인**

```
882 episode(s) -> data/step_labels/260830_step_labels.jsonl

phase                  seconds   share  episodes
grasper_approach          1761   21.2%       870
appendix_lift              834   10.0%       628
cut_approach              2813   33.8%       857
appendix_cut              2910   35.0%       879

boundary               found  missing
appendix_lift            682      200
cut_approach             857       25
appendix_cut             879        3
```

`appendix_lift` 결측 200개 중 143개는 **센서가 죽어 손으로 찍을 예정**인
것이고, 57개가 규칙이 못 찾은 것입니다. 정상입니다.

### 4.3 검수 파일 만들기

```bash
python3 manual_labels.py --taxonomy 260830 seed \
    --labels data/step_labels/260830_step_labels.jsonl \
    --out    data/step_labels/260830_manual.json
```

**확인** — `880 episodes in ... (880 awaiting review)`

---

## 5. GUI 실행

```bash
python3 label_ui.py --taxonomy 260830 --root "$R" \
    --labels data/step_labels/260830_step_labels.jsonl \
    --manual data/step_labels/260830_manual.json
```

```
882 episodes, 880 in data/step_labels/260830_manual.json
-> http://127.0.0.1:8765    every edit saves itself
```

브라우저로 <http://127.0.0.1:8765> 를 엽니다. **트랜스코딩이 없으므로 영상이
바로 나옵니다** (260712와 달리 프록시 빌드를 기다리지 않습니다).

원격 PC에서 볼 때:

```bash
ssh -L 8765:127.0.0.1:8765 <사용자>@<그 PC>
```

포트를 바꾸려면 `--port 9000`. `--host 0.0.0.0`은 인증이 없으므로 신뢰된
네트워크에서만 쓰세요.

*어긋났을 때*

| 증상 | 원인 |
| --- | --- |
| 에피소드 목록이 5개 phase 이름 | `--taxonomy 260830`을 빼먹음 |
| 영상 자리가 비고 404 | 그 에피소드가 제외 대상이거나 클립이 없음 |
| `Address already in use` | `--port`로 다른 번호 지정 |

---

## 6. 검수하기

큐는 **손댈 곳이 있는 270개를 앞으로** 정렬해 둡니다. 위에서부터 내려가면
됩니다.

| 키 | 동작 |
| --- | --- |
| <kbd>←</kbd> <kbd>→</kbd> | 한 프레임 이동 (<kbd>shift</kbd> ×10) |
| <kbd>space</kbd> | 재생 / 정지 |
| <kbd>1</kbd>–<kbd>4</kbd> | 현재 프레임에 그 phase 시작을 찍음 |
| <kbd>x</kbd> | 가장 가까운 경계 삭제 |
| <kbd>r</kbd> | **검수 완료 표시** |
| <kbd>d</kbd> | 이 에피소드 제외 |
| <kbd>j</kbd> <kbd>k</kbd> | 이전 / 다음 에피소드 |
| <kbd>g</kbd> | 경계가 빠진 다음 에피소드 |
| <kbd>t</kbd> | 상수 패널 열기 |

스트립의 경계선은 마우스로 끌어도 됩니다. **모든 편집은 자동 저장**됩니다.

phase 번호: `1` = `grasper_approach`, `2` = `appendix_lift`,
`3` = `cut_approach`, `4` = `appendix_cut`.

### 손라벨 153개

센서가 죽어 규칙이 경계를 못 놓은 에피소드입니다. **조는 영상에 멀쩡히
보입니다** — 홀센서가 정상 대역을 벗어나 상수로 고정된 것뿐이라, 눈으로 찍는 게
유일한 방법입니다(채널로 복구하는 방법은 없습니다. `data/step_labels/260830_README.md`
참조).

- 142개: 그래스퍼가 닫히는 순간에 <kbd>2</kbd>
- 10개: 커터가 열리기 시작하는 순간에 <kbd>3</kbd>
- 1개(`20260830_131550`): 둘 다

나머지 경계는 이미 채워져 있으니 건드리지 마세요.

---

## 7. 상수 적합 (GUI)

<kbd>t</kbd> 또는 헤더의 **constants** 버튼.

경계 (1)과 (2)의 상수는 **260712 값을 그대로 쓰고 있고 이 세션에서 검증된 적이
없습니다.** 다른 조직, 다른 센서, 다른 술자입니다. 이 적합이 끝나기 전의 라벨로
학습하지 마세요.

**순서**

1. **먼저 20개쯤 실제로 검수합니다.** 경계를 옮기고 <kbd>r</kbd>.
   → 도출값을 그대로 둔 채 <kbd>r</kbd>만 누르면 채점이 100%로 나옵니다.
     자기 자신과 비교하는 것이라 아무 의미가 없습니다.
2. 상수를 끌어 봅니다. **노란 점선**이 그 설정에서의 경계이고, 바로 위가 내가
   찍은 마크입니다. 기본값에서 벗어난 항목은 주황색이 됩니다.
3. **score against reviewed** — 경계별 오차를 프레임 단위, 부호 포함으로.
   `+18 f`는 도출이 18프레임 **늦다**는 뜻입니다.
4. **fit (coordinate search)** — 절반으로 맞추고 나머지 절반으로 채점합니다.
   어느 상수가 점수를 올렸는지 경로가 같이 나옵니다.
   → **`held` 점수가 같이 올라야 합니다.** `fit`만 오르면 과적합이니 그 결과는
     버리고 검수를 더 하세요.
5. **re-derive all** — 확정한 상수로 라벨 파일을 다시 씁니다.
   검수·제외한 에피소드는 **건드리지 않습니다.**
6. 3~5를 반복합니다.

상수는 경계별로 묶여 있습니다. `appendix_lift`가 어긋나면 그 그룹만 만지세요.
`appendix_cut`은 페달에서 직접 읽으므로 **조정할 상수가 없습니다.**

---

## 8. 결과 파일

| 파일 | 내용 |
| --- | --- |
| `data/step_labels/260830_excluded.json` | 제외 사유별 목록, 손라벨 대상, 가용 882개 |
| `data/step_labels/260830_boards.json` | 구간별 보드→팔 매핑 (수정 금지, 영상으로 확인된 값) |
| `data/step_labels/260830_step_labels.jsonl` | 도출 라벨 (재도출하면 갱신됨) |
| `data/step_labels/260830_manual.json` | 검수 결과 (편집할 때마다 자동 저장) |

검수분을 도출본 위에 병합해 최종본을 만들 때:

```bash
python3 manual_labels.py --taxonomy 260830 apply \
    --labels data/step_labels/260830_step_labels.jsonl \
    --manual data/step_labels/260830_manual.json \
    --out    data/step_labels/260830_step_labels_final.jsonl
```

무결성 검사:

```bash
python3 manual_labels.py --taxonomy 260830 check \
    --manual data/step_labels/260830_manual.json
```

---

## 9. 하지 말 것

- **`--taxonomy 260830`을 빼지 마세요.** 오류 없이 260712 규칙으로 돕니다.
- **`label_steps_v3.py`를 이 세션에 돌리지 마세요.** 레이아웃도 phase도 다릅니다.
- **`260830_boards.json`을 손으로 고치지 마세요.** 보드가 세션 중 팔을 옮겨
  다녔고(`board-10-l1x`는 S3/S5에서 커터, S10에서 그래스퍼), 이 표는 술기 순서로
  도출한 뒤 영상으로 확인한 값입니다.
- **파일명으로 스트림을 짝짓지 마세요.** 세 레코더가 각자 시계로 이름을 붙여
  1,012개 중 68개가 서로 다릅니다(대부분 1초 차). 코드는 시간으로 매칭합니다
  (`session_260830.match_stem`). 직접 스크립트를 쓸 일이 있으면 그 함수를 쓰세요.
- **적합 전 라벨로 학습하지 마세요.** 위 7단계.

---

## 10. 더 읽을 것

| | |
| --- | --- |
| `data/step_labels/260830_README.md` | 이 라벨링의 신뢰도, 커버리지, 무엇이 측정이고 무엇이 미검증인지. **학습 전 필독** |
| `README.md` | 레포 전체 파이프라인 |
| `docs/step-labels-onboarding.ko.md` | 260712 세션(5 phase + event)의 같은 문서 |
| NAS의 `260830_invivo_appendectomy_report.md` | 수집 당시 장비·품질 보고서 |
