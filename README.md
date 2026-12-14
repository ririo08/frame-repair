# frame-repaier

Premiere Proへ読み込む前のMP4から、孤立した重複フレームを保守的に検出するWindows用ツールです。Pythonの小さなGUIとして実装しており、元動画は変更しません。

## 対応範囲

- MP4 / H.264・HEVC / SDR / CFR
- ファイルまたはフォルダの追加
- MP4ファイル／フォルダのドラッグ＆ドロップ追加
- 解析完了前でも設定できる修復動画の出力先
- 解析中に予約し、全動画のスキャン完了後に順次始まるRIFE一括修復
- FFmpegによる256pxグレースケール解析
- 孤立した重複フレーム候補と信頼度の表示
- 前後フレームに対する相対差による低モーション区間の重複検出
- 重複間隔の規則性に基づく30fps→60fpsケイデンスと長時間静止の保護
- 信頼度90%以上の候補をRIFE補間
- H.264 / HEVCでの全編再エンコード（NVENCを優先、全音声トラックはコピー）
- 出力後のコーデック、解像度、FPS、尺、音声、フレーム数検証
- 近接する修復候補をまとめて抽出し、FFmpegの起動とHEVCシークを削減
- 補間元の一時PNGは可逆圧縮レベル1で抽出（標準圧縮より一時領域を多く使用）
- RIFE v4.6はGPU 0を使用し、幅3000px以上ではGPUメモリ消費を抑えるため読み込み・補間・保存を4:1:4、それ以外は4:4:4で並列処理
- 長大なFFmpegフィルターをファイル経由で渡し、Windowsのコマンド長制限を回避
- GUIでの抽出、RIFE、再エンコード進捗・エラーログ表示
- `logs/YYYY-MM-DD.log`への日別ログ追記（候補フレーム、各工程時間、出力検証値を含む）

HDR・VFRは安全のため解析対象外です。RIFE修復は8-bit SDR素材だけを対象とします。

## 起動方法

Windows x64で以下を準備してください。

- Python 3.11以降（Tkinterを含む）
- [FFmpeg と FFprobe](https://ffmpeg.org/download.html)（両方をPATHに追加）
- RIFE修復にはVulkan対応GPUとドライバー、および [Microsoft Visual C++ v14 再頒布可能パッケージ（x64）](https://aka.ms/vc14/vc_redist.x64.exe) が必要です。`vcomp140.dll` は同梱していません。DLLが見つからない場合は、このパッケージをインストールしてください。

プロジェクトのルートで以下を実行します。最初のコマンドでNumPyとtkinterdnd2をインストールします。

```powershell
python -m pip install -r requirements.txt
python frame-repaier.py
```

起動時にFFmpegでCUDAによる縮小を試し、成功した場合は「高速GPUスキャン」を自動でオンにします。8-bit 4:2:0のH.264・HEVCをNVIDIA GPUでデコード・縮小します。対象外の素材はCPUで解析し、GPU処理に失敗した場合もCPUで最初から解析します。縮小方式の違いにより候補や信頼度が変わる場合があるため、CPUで解析する場合は動画を追加する前にチェックを外してください。

修復開始時に「高速エンコード」をオンにしていると、H.264・HEVCのNVENCプリセットを標準のP4からP2に切り替えます。画質が変わったりファイルサイズが大きくなったりする場合があります。CPUエンコードの設定は変わりません。

RIFE修復には、[rife-ncnn-vulkan 20221029](https://github.com/nihui/rife-ncnn-vulkan/tree/20221029) にペア補間用の `-p` を追加したWindows版を同梱しています。前後2枚ごとに中間画像を1枚だけ生成します。公式版にはこのオプションがないため、同梱exeは公式版で上書きしないでください。

補間モデルは同梱の `rife-v4.6` を使用します。

```text
tools/rife-ncnn-vulkan/rife-ncnn-vulkan.exe
```

「全動画をRIFE修復」を実行すると、修復対象に加えて「クリーン」（候補0件）の動画も出力先にそのままコピーします。再エンコードは行いません。不要な場合は処理開始前に「クリーンもコピーする」（初期オン）を外してください。解析中に予約した場合はスキャン完了時の設定を使います。対象外の動画や、候補があってもすべて信頼度90%未満の動画はコピーしません。

元動画は変更せず、選択した出力先へ同名MP4を作成します。同名ファイルが存在する場合は修復動画に `_repaired`、コピーに `_copy` を付け、必要に応じて連番を追加します。

## コマンドラインで実行

引数なしで起動するとGUIが開きます。`-i`（`--input`）と `-o`（`--output`）を指定すると、GUIを開かずに解析から出力まで実行します。

```powershell
# 1本だけ処理して出力ファイル名を指定
python frame-repaier.py -i "D:\Videos\input.mp4" -o "D:\Output\fixed.mp4"

# フォルダ直下のMP4を一括処理
python frame-repaier.py -i "D:\Videos" -o "D:\Output"
```

単一MP4の出力先にはフォルダも指定できます。新規の出力先は末尾が `.mp4` ならファイル、それ以外はフォルダとして扱います。ファイル名を指定した場合、既存ファイルは上書きせずエラーになります。フォルダ出力ではGUIと同じ規則で別名を付けます。

| オプション | 動作 |
| --- | --- |
| `--cpu` | GPUの自動選択を無効にし、スキャンにCPUを使用。RIFE補間にはGPUが必要 |
| `--fast-nvenc` | NVENC使用時に高速設定（P2）を有効化 |
| `--no-copy-clean` | 候補0件の動画をコピーせずスキップ |
| `-h`、`--help` | ヘルプを表示 |

各動画を順に処理し、進捗と集計を標準出力、エラーを標準エラー出力に表示します。候補があっても補間対象がない動画はスキップします。終了コードは成功（スキップ含む）が `0`、対象外の素材を含む処理失敗が1件以上あれば `1`、引数エラーは `2` です。

## 同梱RIFEの再ビルド

Visual Studio 2022のx64開発者用PowerShellでVulkan SDK、CMake、Ninjaを利用します。以下はこのリポジトリのルートから実行します。

```powershell
git clone --branch 20221029 --recursive https://github.com/nihui/rife-ncnn-vulkan.git .verify/rife-src
git -C .verify/rife-src apply --ignore-whitespace (Resolve-Path tools/rife-ncnn-vulkan/pairs.patch)
cmake -S .verify/rife-src/src -B .verify/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build .verify/build --target rife-ncnn-vulkan
Copy-Item .verify/build/rife-ncnn-vulkan.exe tools/rife-ncnn-vulkan/
```

## ライセンス

本体と本プロジェクト独自の変更には [MITライセンス](LICENSE)（Copyright © 2026 ririo08）を適用します。同梱物にはそれぞれのライセンスが適用されます。

| 同梱物 | 出典とライセンス |
| --- | --- |
| 改修版 rife-ncnn-vulkan | [nihui版 20221029](https://github.com/nihui/rife-ncnn-vulkan/tree/20221029)・[MIT](tools/rife-ncnn-vulkan/LICENSE)・[変更パッチ](tools/rife-ncnn-vulkan/pairs.patch) |
| RIFE v4.6 モデル | [Practical-RIFE](https://github.com/hzwer/Practical-RIFE/blob/ae0c639856a332cd1d2a297f9398cec69e3001a7/README.md)・[MIT](tools/rife-ncnn-vulkan/rife-v4.6/LICENSE)・[ncnn形式の配布元](https://github.com/nihui/rife-ncnn-vulkan/tree/20221029/models/rife-v4.6) |
| ncnn、glslang、libwebp | [著作権表示とライセンス一覧](tools/rife-ncnn-vulkan/THIRD-PARTY-NOTICES.txt) |

Python、NumPy、tkinterdnd2、FFmpeg、FFprobe、Microsoft Visual C++ ランタイムは同梱していません。各配布元の利用条件に従ってください。
