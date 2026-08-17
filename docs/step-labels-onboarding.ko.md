# 260712 스텝 라벨 전처리 — 온보딩 가이드

수술 단계(phase) 라벨을 만들고 손으로 고치는 전체 과정입니다.
**데이터가 하나도 없는 컴퓨터**를 가정하고 처음부터 적었습니다.

읽는 순서대로 따라 하시면 됩니다. 각 단계 끝에 "여기까지 됐으면 이게 보입니다"를
적어뒀으니, 그게 안 보이면 다음으로 넘어가지 말고 [문제 해결](#8-문제-해결)을
보세요.

---

## 0. 전체 그림

```
Synology NAS
  │  ① 내려받기 (MCU 39MB / 영상 57GB)
  ▼
/data4/.../surgilogger_collected_data_260712_appendectomy_exvivo/
  │  ② label_steps_v3.py     채널에서 라벨을 자동으로 뽑는다
  ▼
data/step_labels/260712_step_labels_v3.jsonl        ← 자동 생성물
  │  ③ label_ui.py           브라우저에서 눈으로 보고 손으로 고친다
  ▼
data/step_labels/260712_manual.json                 ← 사람이 고친 것
  │  ④ manual_labels.py apply  둘을 합친다
  ▼
최종 라벨 (수동 검토분이 자동 생성분을 덮어씀, 제외한 에피소드는 빠짐)
```

**중요한 것 하나**: ②는 영상이 필요 없습니다. MCU 채널(39MB)만 있으면 됩니다.
영상 57GB는 ③에서 눈으로 확인할 때만 필요합니다. 라벨만 다시 만들 거라면
39MB만 받으세요.

---

## 1. 준비물

### 디스크

| 받을 것 | 용량 | 언제 필요한가 |
| --- | --- | --- |
| `MCU/` | **39 MB** | 항상 (라벨의 근거가 되는 채널) |
| `Blackmagic/` | **57 GB** | UI에서 영상을 볼 때 |
| `NI6009/` | 32 MB | 힘 데이터. 스텝 라벨에는 안 씀 |
| `Camera/` | 3.6 GB | 안 씀 (내시경 조명 때문에 거의 안 보임) |
| `Realsense/` | **487 GB** | 안 씀 |

스텝 라벨 작업에는 **MCU + Blackmagic = 약 57GB**면 충분합니다.
Realsense는 받지 마세요.

UI를 쓰면 영상 프록시 캐시가 `results/proxy/`에 추가로 쌓입니다
(564개 전부 만들면 약 530MB).

### 소프트웨어

```bash
# 파이썬 3.10 이상
python3 --version

# 라벨 생성에 필요한 것 (이것만 있으면 ②까지 됩니다)
pip install numpy h5py

# UI를 쓸 거면 ffmpeg도 필요합니다 (영상 변환 + 검증)
ffmpeg -version
ffprobe -version
# 없으면:  sudo apt install ffmpeg

# 테스트를 돌릴 거면
pip install pytest
# 브라우저 로직 테스트는 node를 씁니다. 없으면 그 테스트만 건너뜁니다
node --version
```

`pandas`, `scipy`, `pyarrow`, `lerobot`은 이 문서의 작업에는 필요 없습니다
(저장소의 다른 파이프라인용입니다).

### 계정

NAS 접속 계정이 필요합니다. **팀에 요청해서 받으세요.**
(자격증명은 이 저장소에 커밋하지 않습니다.)

---

## 2. 데이터 내려받기

### 이미 서버에 있는 경우 — 먼저 확인하세요

사내 서버라면 이미 받아져 있을 수 있습니다.

```bash
ls -d /data4/Surgilogger_collected_datas/appendectomy_exvivo/surgilogger_collected_data_260712_*
```

경로가 나오면 다운로드는 건너뛰고 [3장](#3-데이터-위치-확인)으로 가세요.

### 처음 받는 경우

내려받기 스크립트는 Synology FileStation API를 재귀적으로 긁어옵니다.
이어받기가 되고, 크기가 같은 파일은 건너뜁니다. 도중에 끊겨도 다시 실행하면
됩니다.

```bash
# 스크립트 위치 예: ~/dl_260712.py
# 안에서 이 네 개를 자기 환경에 맞게 고칩니다
#   BASE     = "https://<NAS 주소>:8011"
#   ACCOUNT  = "<계정>"          ← 팀에서 받은 값
#   PASSWD   = "<비밀번호>"       ← 팀에서 받은 값
#   SRC      = "/PhysicalAI/260712_rabbit"
#   DST      = "/data4/rabbit_raw/260712_rabbit"

python3 ~/dl_260712.py
```

**용량을 아끼려면** `MCU`와 `Blackmagic`만 받도록 `SRC`를 하위 폴더로 좁혀서
두 번 실행하는 편이 낫습니다. 전체를 받으면 550GB가 넘습니다.

```bash
df -h /data4      # 받기 전에 여유 공간을 확인하세요
```

### 여기까지 됐으면

```bash
R=/data4/.../surgilogger_collected_data_260712_appendectomy_exvivo
ls $R/MCU/4_left_gripper | wc -l     # 585
ls $R/MCU/5_right_cutter | wc -l     # 585
ls $R/Blackmagic/*.mp4    | wc -l    # 585
```

585개가 나와야 합니다. 585개는 촬영된 전체 에피소드 수이고,
그중 **564개**가 라벨링 가능합니다(나머지는 영상이나 보드 파일이 없거나
h5가 손상됨 — `data/step_labels/260712_unreadable.json`에 기록되어 있습니다).

---

## 3. 데이터 위치 확인

앞으로 나오는 모든 명령에서 `$ROOT`를 이 경로로 씁니다.

```bash
export ROOT=/data4/Surgilogger_collected_datas/appendectomy_exvivo/surgilogger_collected_data_260712_appendectomy_exvivo
```

디렉토리 구조는 이렇게 생겼습니다.

```
$ROOT/
├── Blackmagic/                                   내시경 영상 (4K 60fps)
│   ├── episode_hyperdeck_20260712_104527.mp4     ← 실제 영상
│   └── episode_hyperdeck_20260712_104527.h5      ← 영상 시작 시각(start_unix)
├── MCU/
│   ├── 4_left_gripper/
│   │   └── episode_20260712_104527.h5            ← 왼쪽 그리퍼 채널
│   └── 5_right_cutter/
│       └── episode_20260712_104527.h5            ← 오른쪽 커터 채널
├── NI6009/                                       힘 데이터 (안 씀)
├── Camera/                                       웹캠 (안 씀)
├── Realsense/                                    스테레오 (안 씀)
└── readme.txt                                    데이터 수집자가 쓴 설명
```

**에피소드 이름**은 `20260712_104527` 형태(날짜_시각)이고, 모든 스트림에서
같은 이름을 씁니다. 파일 접두어만 다릅니다.

MCU h5 안에 들어 있는 채널:

| 채널 | 뜻 | 라벨에 쓰이는가 |
| --- | --- | --- |
| `timestamp` | 유닉스 시각 (영상과 같은 시계) | ✅ 모든 정렬의 기준 |
| `grip` | 턱 열림 정도 0~100 | ✅ 세 경계를 여기서 뽑음 |
| `rcm_position` | 도구 끝 3차원 위치 (mm) | ✅ 움직임 판정 |
| `dist` | 삽입 깊이 (mm) | ⚠️ v1에서 쓰다가 문제가 되어 뺐음 |
| `raw_quat`, `rcm_quat_rel` | 자세 | 안 씀 |

---

## 4. 라벨 자동 생성

```bash
cd ~/rosota-preprocessing

python3 label_steps_v3.py \
  --root $ROOT \
  --src  data/step_labels/260712_step_labels.jsonl \
  --out  data/step_labels/260712_step_labels_v3.jsonl
```

`--src`가 헷갈릴 수 있는데, **v1 라벨 파일은 이미 저장소에 들어 있습니다.**
v3는 v1에서 두 가지만 가져다 씁니다: 에피소드별 **프레임 수/fps/시각 범위**와
v1이 찾아둔 grasp 시각(되짚어 올라갈 기준점). 라벨 자체는 전부 다시 계산합니다.
그래서 이 단계에는 영상이 필요 없습니다.

30초쯤 걸리고, 끝나면 이런 표가 나옵니다.

```
564 episodes -> data/step_labels/260712_step_labels_v3.jsonl

phase               seconds   share  episodes
cut_approach           1813   41.1%       462
lift                    909   20.6%       527
grasp_approach          852   19.3%       537
preparing               492   11.1%       545
post_cut_retract        350    7.9%       525

event               episodes  missing
grasp_open               537       27
grasp_close              527       37
cut                      525       39

30 episode(s) have no MCU file for one of the boards, so they can carry no events at all
```

**이벤트와 경계는 같은 숫자입니다.** `grasp_open`은 `grasp_approach`가 시작하는
프레임 그 자체이고, `grasp_close`는 `lift`의, `cut`은 `post_cut_retract`의
시작 프레임입니다. 같은 곳에서 읽어오므로 어긋날 수 없습니다.

이벤트가 비어 있으면 그 phase도 없다는 뜻이고, 내역은 이렇습니다.

| 이벤트 | 결측 | MCU 파일 없음 | 채널에 그 동작이 없음 | 검출 실패 |
| --- | --- | --- | --- | --- |
| `grasp_open` | 27 | 14 | 8 | 5 |
| `grasp_close` | 37 | 14 | 18 | 5 |
| `cut` | 39 | 30 | 1 | 8 |

MCU 녹화가 없는 30개는 채널이 아예 없어서 이벤트를 만들 수 없습니다. 나머지는
클립 안에서 턱이 열리거나 닫히지 않는 경우이고, 이벤트별 5~8개가 **사람은 찾았는데
규칙이 놓친** 잔여분입니다 — UI에서 그것들만 손으로 찍으시면 됩니다.

네 경계 전부가 **두 grip 채널만으로** 나옵니다. 각각은 이미 움직이고 있는 턱의
임계값 통과 지점이고, 약간의 리드(사람은 동작이 *시작될 때* 찍습니다)가 붙습니다.

| 경계 | 채널 | 규칙 | 리드 |
| --- | --- | --- | --- |
| `grasp_open` | 왼쪽 grip | 마지막 상향 30 통과 | 0.08초 전 |
| `grasp_close` | 왼쪽 grip | 마지막 하향 35 통과 | 0.30초 전 |
| `cut_approach` | 오른쪽 grip | 첫 +10 상승 | — |
| `cut` | 오른쪽 **삽입 깊이** | 최대 전진점 | 0.33초 전 |

`cut`만 grip이 아니라 삽입 깊이입니다. grip으로도 잡히지만 최악 오차가
812프레임 대 178프레임으로 4.6배 나쁩니다 — 커터가 여러 번 열고 반쯤 닫는
에피소드에서는 plateau가 하나로 잡히지 않기 때문입니다.

임계값과 리드는 **검토한 198개의 절반으로 맞추고 나머지 절반으로 채점**했습니다.
학습/홀드아웃이 2%p 내로 일치하므로 외운 값이 아닙니다.

라벨의 정의와 근거는 [`data/step_labels/README.md`](../data/step_labels/README.md)에
정리되어 있습니다. 요약하면 모든 경계가 **턱이 움직이기 시작하는 순간**입니다.

```
preparing | grasp_approach        왼쪽 턱이 열리기 시작
grasp_approach | lift             왼쪽 턱이 닫히기 시작
lift | cut_approach               오른쪽 턱이 열리기 시작
cut_approach | post_cut_retract   오른쪽 턱이 닫히기 시작 (= cut)
```

라벨은 이 순서를 **절대 역행하지 않습니다**(isotonic DP로 강제).

---

## 5. UI로 손으로 검토하기

### 서버 띄우기

```bash
python3 label_ui.py \
  --root   $ROOT \
  --labels data/step_labels/260712_step_labels_v3.jsonl \
  --manual data/step_labels/260712_manual.json \
  --all --jobs 24
```

- `--all` : 564개 영상 프록시를 미리 다 만듭니다. **처음 한 번만** 필요하고
  코어 수에 따라 15분~1시간 걸립니다. 캐시(`results/proxy/`)에 남으니
  다음부터는 즉시 뜹니다. 생략하면 에피소드를 열 때마다 그것만 변환합니다
  (짧은 건 20초, 긴 건 4분).
- `--jobs 24` : 동시 변환 개수. 코어가 많으면 올리세요.

원본이 **4K 10-bit HEVC**라서 브라우저가 재생하지 못합니다. 그래서 960px H.264
프록시로 변환합니다. **프레임 수는 그대로 보존**되므로 프록시의 N번 프레임이
라벨이 가리키는 N번 프레임과 정확히 같습니다.

### 브라우저에서 열기

`http://127.0.0.1:8765`

**원격 서버라면** 서버가 `127.0.0.1`에만 열려 있어 밖에서 접속되지 않습니다
(의도한 것입니다 — 인증이 없는 도구라 외부에 노출하면 안 됩니다).
VS Code Remote-SSH로 접속해 계시면 하단 **PORTS 탭 → Forward a Port → 8765**
하시면 노트북 브라우저에서 `http://localhost:8765`로 열립니다.
아니면 SSH 터널을 쓰세요.

```bash
ssh -L 8765:127.0.0.1:8765 <계정>@<서버>
```

### 화면 읽는 법

```
[ 영상 ]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━   ← 내 라벨 (경계를 드래그)
▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬   ← derived (자동 생성분, 비교용)
  [grasp_open] [grasp_close]        [cut]     ← 이벤트 핀 (드래그 가능)
∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿   ← grip   (파랑=그리퍼, 분홍=커터)
∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿∿   ← speed (같은 색 규칙)
```

경계를 어디에 둘지 판단할 때 **grip 그래프를 보세요.** 파란 선이 올라가기
시작하는 곳이 `grasp_open`, 내려가기 시작하는 곳이 `grasp_close`,
분홍 선이 올라가기 시작하는 곳이 `cut_approach` 시작입니다.

### 키

| 키 | 하는 일 |
| --- | --- |
| `←` `→` | 1프레임 이동 (`shift`와 함께 10프레임) |
| `space` | 재생 / 정지 |
| `1`~`5` | 재생헤드 위치에 해당 phase 시작점 찍기 |
| `q` `w` `e` | `grasp_open` / `grasp_close` / `cut` 찍기 (같은 키 다시 = 해제) |
| | 자동 라벨이 이미 네 경계를 다 찍어주니, 보통은 어긋난 것만 드래그하면 됩니다 |
| `x` | 가장 가까운 경계 삭제 |
| `j` `k` | 이전 / 다음 에피소드 |
| `r` | 검토 완료(reviewed) 토글 |
| `d` | 이 에피소드 제외(excluded) 토글 |

**이벤트와 경계는 하나로 묶여 있습니다.** `e`로 `cut`을 찍으면
`post_cut_retract` 경계가 같이 생기고, 경계를 드래그하면 이벤트가 따라옵니다.

**저장 버튼이 없습니다.** 모든 편집이 자동 저장됩니다(0.25초 디바운스).
편집하면 `reviewed`가 자동으로 켜집니다.

### 제외(exclude)는 언제 쓰나

단계 순서를 따르지 않거나 데이터가 이상한 에피소드입니다.
제외해도 **목록에 `✗`로 남고 계속 열어볼 수 있습니다** — 판단을 다시
들여다볼 수 있게 일부러 그렇게 했습니다. 헤더의 `next ✗` 버튼으로
제외한 것만 순회할 수 있고, 데이터셋에서 실제로 빠지는 것은
`apply` 할 때입니다.

### 여기까지 됐으면

`data/step_labels/260712_manual.json`에 편집 내용이 쌓입니다.
서버 콘솔에 `[save] 20260712_112403  5 marks  reviewed` 같은 줄이 찍힙니다.

---

## 6. 라벨 품질 확인하고 규칙 고치기

손으로 검토한 에피소드는 **정답**이 됩니다. 자동 생성 규칙이 그 정답을
얼마나 재현하는지 볼 수 있습니다.

```bash
# 파일이 규칙(프레임 증가, 어휘, 단방향 순서)을 지키는지
python3 manual_labels.py check --manual data/step_labels/260712_manual.json

# 자동 라벨이 내 검토분과 어디서 어긋나는지, 경계별 오차
python3 manual_labels.py score \
  --root $ROOT \
  --src  data/step_labels/260712_step_labels.jsonl \
  --manual data/step_labels/260712_manual.json

# 임계값들을 내 검토분에 맞춰 격자 탐색
python3 manual_labels.py tune \
  --root $ROOT \
  --src  data/step_labels/260712_step_labels.jsonl \
  --manual data/step_labels/260712_manual.json
```

`score`는 이런 형태로 나옵니다 (숫자는 검토한 에피소드 수에 따라 달라집니다).

```
7 reviewed episode(s); per-frame agreement 88.0%

phase              onset error (s)     n   derived is
preparing             +0.00 +- 0.00     7   on time
grasp_approach        +0.00 +- 0.30     7   on time
lift                  +0.00 +- 0.09     7   on time
```

`onset error`는 자동 라벨의 시작점이 내 라벨보다 얼마나 이르거나 늦은지입니다.
`+`면 늦음, `-`면 이름. 뒤의 `+- 값`이 에피소드 간 편차이니, 편차가 크면
특정 에피소드만 크게 어긋나는 것이라 그 에피소드를 따로 보세요.

> **`tune` 결과를 그대로 믿지 마세요.** 프레임 가중 평균이라 **긴 에피소드가
> 지표를 지배합니다.** 실제로 한 번은 `tune`이 고른 값이 긴 것 3개를 살리고
> 짧은 것 3개를 죽이는 3승 3패였습니다. 에피소드별로 나눠서 보세요.

`score`가 특정 경계에서 계속 어긋나면 그건 임계값 문제가 아니라
**규칙이 틀린 것**일 수 있습니다. 실제로 그렇게 세 번 규칙을 고쳤습니다
(자세한 내용은 `git log`와 `data/step_labels/README.md`의 *What changed*).

조절 가능한 값은 `--help`에 다 있습니다.

```bash
python3 label_steps_v3.py --help
```

자주 만지는 것:

| 옵션 | 기본값 | 뜻 |
| --- | --- | --- |
| `--open-grip` | 55 | 왼쪽 턱이 "열렸다"고 볼 grip % |
| `--grasp-hold-ratio` | 0.3 | 짧은 쥐기와 진짜 grasp를 가르는 비율 |
| `--cutter-open-gain` | 10 | 커터가 "열렸다"고 볼 grip 상승 폭 |
| `--move-hi` / `--move-lo` | 5 / 3 | 움직임 판정 on/off (mm/s) |

---

## 6b. 이벤트가 빠진 에피소드 처리

`grasp_open`, `grasp_close`, `cut`은 각각 phase 경계이므로, 하나가 비어 있으면
그 phase도 없습니다. 어느 에피소드가 왜 비었는지 이름으로 뽑습니다.

```bash
python3 list_gaps.py --root $ROOT \
  --labels data/step_labels/260712_step_labels_v3.jsonl \
  --manual data/step_labels/260712_manual.json
```

세 부류로 갈라줍니다.

| 부류 | 뜻 | 할 일 |
| --- | --- | --- |
| **missed** | 채널에 그 순간이 보이는데 규칙이 못 찾음 | **UI에서 손으로 찍으세요** |
| not in the clip | 채널은 있는데 턱이 실제로 그 동작을 안 함 | 그냥 두거나, 시술이 없었으면 제외 |
| no MCU file | 두 보드 중 하나가 녹화되지 않음 | 읽을 채널이 없으니 **제외**하세요 |

결과는 `data/step_labels/260712_gaps.json`에도 저장되고, UI가 같은 목록을 씁니다.

UI에서는 이렇게 보입니다.

- 결측 에피소드는 목록에서 **`!` 표시**가 붙고 **검토분 바로 다음으로 정렬**됩니다
- 헤더의 **`next !` 버튼** 또는 **`g` 키**로 결측만 순회합니다
- 그 에피소드를 열면 상단에 `no grasp_close — place it and the boundary follows`가 뜹니다
- `q`/`w`/`e`로 찍으면 **경계가 같이 생깁니다** (이벤트 = 경계)

## 7. 최종 파일 만들기

```bash
python3 manual_labels.py apply \
  --labels data/step_labels/260712_step_labels_v3.jsonl \
  --manual data/step_labels/260712_manual.json \
  --out    data/step_labels/260712_step_labels_final.jsonl
```

```
126 manual episode(s) merged, 12 excluded and dropped -> 552 rows in ...
    dropped 20260712_104527
    ...
```

- 검토한 에피소드는 **수동 라벨이 자동 라벨을 덮어씁니다** (`label_source: manual`)
- 제외한 에피소드는 **출력에서 빠집니다** (몇 개가 빠졌는지 콘솔에 찍힙니다)
- 나머지는 자동 라벨 그대로 (`label_source: derived`)

### 커밋할 때

```bash
git add data/step_labels/           # 라벨 파일과 수동 검토 파일
git commit -m "..."
```

**`results/`는 커밋하지 마세요.** 영상 프록시와 렌더 결과물이라 GB 단위이고
`.gitignore`에 들어 있습니다. 언제든 다시 만들 수 있습니다.

`data/step_labels/260712_manual.json`은 **사람의 노동이 들어간 파일이라 반드시
커밋하세요.** 다시 만들 수 없습니다.

---

## 8. 문제 해결

### 영상이 안 나온다 / 계속 같은 화면이다

거의 항상 **그 에피소드 프록시가 아직 안 만들어진 것**입니다.
화면에 `building this clip…`이 떠 있는지 보세요.

```bash
# 프록시 몇 개 만들어졌는지
ls results/proxy/*.mp4 | wc -l          # 564면 전부 완료

# 지금 변환 중인지
pgrep -c -x ffmpeg
```

브라우저가 실제로 뭘 요청하는지 봐야 하면 `--access-log`를 켜세요.
`/proxy/...` 요청이 아예 없으면 프록시 대기 중이고, 요청은 가는데 4xx/5xx가
찍히면 서버 문제입니다.

```bash
python3 label_ui.py ... --access-log
```

### 프록시가 깨진 것 같다

프레임 수가 원본과 같은지 확인하면 됩니다.

```bash
ffprobe -v error -count_frames -select_streams v:0 \
        -show_entries stream=nb_read_frames -of csv=p=0 \
        results/proxy/20260712_112403.mp4      # 941 이 나와야 함
```

다르거나 오류가 나면 그 파일만 지우고 에피소드를 다시 열면 재생성됩니다.
(승격 전에 `ffprobe` 검증을 하므로 깨진 파일이 자리를 차지하는 일은
이제 없어야 합니다.)

### `--fresh`로 다시 시드했는데 검토 내용이 사라질까 걱정된다

`seed --fresh`는 **reviewed/excluded 에피소드를 보존합니다.**
지우려면 `--force`를 명시해야 합니다.

```bash
python3 manual_labels.py seed \
  --labels data/step_labels/260712_step_labels_v3.jsonl \
  --out    data/step_labels/260712_manual.json --fresh -n 12
# keeping 7 reviewed/excluded episode(s) that --fresh would have dropped: ...
```

### `check`가 "runs backwards"라고 한다

라벨이 순서를 역행했다는 뜻입니다. UI에서 고치면 서버가 애초에 막으니
보통 손으로 JSON을 편집했을 때 납니다. 순서는 이것뿐입니다.

```
preparing < grasp_approach < lift < cut_approach < post_cut_retract
```

### 테스트를 돌리고 싶다

```bash
pytest tests/ -q
```

`node`가 없으면 브라우저 로직 테스트 하나만 건너뜁니다.

---

## 9. 스크립트 요약

| 파일 | 하는 일 |
| --- | --- |
| `label_steps_v3.py` | 채널에서 라벨 자동 생성. 영상 불필요. **유일한 구현입니다** |
| `label_ui.py` | 브라우저 UI. 경계·이벤트를 손으로 수정, 자동 저장 |
| `manual_labels.py` | `seed` / `check` / `score` / `tune` / `apply` |
| `list_gaps.py` | 이벤트가 빠진 에피소드를 이유별로 분류해서 이름을 뽑습니다 |
| `visualize_step_labels.py` | 라벨을 영상에 얹어 mp4로 렌더 (검토용 영상) |
| `data/step_labels/README.md` | 라벨의 정의, 근거, 신뢰도, 알려진 한계 |

`label_steps_v3.py`와 `manual_labels.py`, `label_ui.py`는 **같은 `ORDER`와
`EVENTS`를 공유**합니다. 단계 이름을 바꾸려면 `label_steps_v3.py` 한 곳만
고치면 나머지가 따라옵니다.
