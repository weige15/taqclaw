import argparse
import json
from pathlib import Path

from .demo import preview


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="taqclaw", description="混合精度預算與開發題評測"
    )
    commands = parser.add_subparsers(required=True, dest="command")
    demo = commands.add_parser(
        "demo", help="用合成請求模擬 W8 層數預算（免權重、免 GPU）"
    )
    demo.add_argument(
        "--config", type=Path, help="自訂 TOML 設定檔（預設使用套件內建設定）"
    )
    evaluation = commands.add_parser(
        "evaluate",
        help="建立等量切分、G04 題單與 router 輸入，僅評分開發題",
        description="從 local/dev 讀取公開資料，將清單和報告存入 local/runs/<run_id>/。未提供預測時只抽查評分器。",
    )
    evaluation.add_argument(
        "--fetch", action="store_true", help="下載缺少的固定版本公開檔案"
    )
    evaluation.add_argument("--candidate", type=Path, help="開發題預測 JSONL")
    evaluation.add_argument(
        "--reference", type=Path, help="成對比較用的開發題預測 JSONL"
    )
    rank = commands.add_parser("rank", help="用合成張量產生 TAQ-IS 排名與逐層配置")
    rank.add_argument("--seed", type=int, help="固定亂數種子（預設 20270103）")
    rank.add_argument(
        "--save-g04",
        type=Path,
        metavar="FILE",
        help="另存合成 K=16 配置，僅供 G04 推論檢查，不覆寫既有檔案",
    )
    calibration = commands.add_parser(
        "calibrate", help="單卡 FP16 校正，固定 Math、Logic 各 8 題"
    )
    calibration.add_argument(
        "--questions", type=Path, help="G02 calibration.jsonl（核對 SHA-256）"
    )
    calibration.add_argument(
        "--stability",
        action="store_true",
        help="核對 G05.1 並共用 16 次前向計算三個固定種子",
    )
    args = parser.parse_args()
    if args.command == "calibrate":
        try:
            from .calibration import execute

            print(execute(args.questions, stability=args.stability))
        except ImportError as error:
            calibration.error(f"{error}，請安裝 model 選用依賴")
        except (OSError, ValueError) as error:
            calibration.error(str(error))
        return
    if args.command == "rank":
        try:
            from .taq import g04_config, simulate

            report = simulate(args.seed) if args.seed is not None else simulate()
            if args.save_g04 is not None:
                payload = json.dumps(g04_config(report), indent=2) + "\n"
                args.save_g04.parent.mkdir(parents=True, exist_ok=True)
                with args.save_g04.open("x", encoding="utf-8", newline="\n") as output:
                    output.write(payload)
        except ImportError as error:
            rank.error(f"{error}，請安裝 taq 選用依賴")
        except FileExistsError:
            rank.error(f"{args.save_g04} 已存在，請指定新檔名")
        except (ValueError, OSError) as error:
            rank.error(str(error))
        print(json.dumps(report, indent=2))
        return
    if args.command == "evaluate":
        from .evaluation import evaluate

        try:
            report = evaluate(args.fetch, args.candidate, args.reference)
        except (OSError, ValueError) as error:
            hint = ""
            if (
                isinstance(error, FileNotFoundError)
                and error.filename
                and Path(error.filename).parent == Path("local/dev")
            ):
                hint = "。缺公開資料時可用 --fetch"
            evaluation.error(f"{error}{hint}")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    try:
        report = preview(args.config)
    except (OSError, ValueError) as error:
        demo.error(f"無法載入設定 {args.config or 'experiment.toml'}，{error}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
