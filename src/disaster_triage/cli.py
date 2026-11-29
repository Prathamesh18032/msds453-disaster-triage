"""Thin CLI for the local experiment workflow."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys


def _transformer_actions(subparsers):
    parser = subparsers.add_parser("transformer", help="bounded DistilBERT research campaign")
    actions = parser.add_subparsers(dest="transformer_action", required=True)
    for action in ("prepare", "run", "collect", "verify"):
        step = actions.add_parser(action)
        step.add_argument("--root", type=Path, default=Path.cwd())
        step.add_argument("--campaign-id", required=True)
        if action in ("prepare", "run"):
            step.add_argument("--source-root", type=Path)
        if action == "prepare":
            step.add_argument("--freeze", type=Path, required=True)
        if action in ("run", "collect"):
            step.add_argument("--results", type=Path, required=action == "collect")
            step.add_argument("--return-index-sha256")
        if action == "run":
            step.add_argument("--input", type=Path)
            step.add_argument("--receipt-sha256")
            step.add_argument("--stage", choices=("pilot", "screen", "repeat"), required=True)
            step.add_argument("--backend", choices=("cuda", "mps", "cpu"), required=True)
            step.add_argument("--execution", choices=("auto", "serial"), default="auto")
            step.add_argument("--batch", type=int, choices=(8, 4, 2), default=8)
            step.add_argument("--privacy-confirmed", action="store_true")
            step.add_argument("--gpu-hours-left", type=float)
            step.add_argument("--session-hours-left", type=float)
            step.add_argument("--segment-hours", type=float, default=2)
        if action == "verify":
            step.add_argument("--seal", action="store_true", help="write the Slice 8 scope handoff and stop this campaign")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="disaster-triage")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "smoke", "budget-summary"):
        command = sub.add_parser(name)
        command.add_argument("--root", type=Path, default=Path.cwd())
        command.add_argument("--config", type=Path)
        command.add_argument("--device")
        if name == "smoke":
            command.add_argument("--stage", choices=("offline", "pretrained", "resume"), default="offline")
            command.add_argument("--source-root", type=Path, default=Path.cwd())
            command.add_argument("--resume-dir", type=Path)
    data = sub.add_parser("data", help="local dataset preparation; human audit required")
    actions = data.add_subparsers(dest="data_action", required=True)
    for name in ("inspect", "prepare-audit", "freeze", "verify"):
        command = actions.add_parser(name)
        command.add_argument("--root", type=Path, default=Path.cwd())
        if name in ("prepare-audit", "freeze"):
            command.add_argument("--source-root", type=Path)
        if name == "freeze":
            command.add_argument("--decisions", type=Path, required=True)
        if name == "verify":
            command.add_argument("--freeze", type=Path, required=True)
    classical = sub.add_parser("classical", help="local CPU classical model selection")
    classical_actions = classical.add_subparsers(dest="classical_action", required=True)
    for name in ("run", "verify"):
        command = classical_actions.add_parser(name)
        command.add_argument("--root", type=Path, default=Path.cwd())
        command.add_argument("--freeze", type=Path, required=True)
        command.add_argument("--campaign-id", required=True)
        if name == "run":
            command.add_argument("--source-root", type=Path)
    _transformer_actions(sub)
    evaluation = sub.add_parser("evaluation", help="locked development and held-out evaluation")
    evaluation_actions = evaluation.add_subparsers(dest="evaluation_action", required=True)
    for action in ("probe", "prepare", "final", "verify"):
        step = evaluation_actions.add_parser(action)
        step.add_argument("--root", type=Path, default=Path.cwd())
        step.add_argument("--campaign-id", required=True)
        step.add_argument("--selection-lock-sha256", required=True)
        if action == "probe":
            step.add_argument("--source-root", type=Path)
        if action in ("final", "verify"):
            step.add_argument("--readiness-sha256", required=True)
    demo = sub.add_parser("demo", help="open the local Disaster Triage Desk")
    demo_actions = demo.add_subparsers(dest="demo_action", required=True)
    serve = demo_actions.add_parser("serve", help="serve the prototype on this computer")
    serve.add_argument("--root", type=Path, default=Path.cwd(), help="root containing the accepted private assets")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--candidate", help="private context candidate bundle directory relative to the root")
    serve.add_argument("--candidate-sha256")
    serve.add_argument("--review-context", action="store_true",
                       help="enable explicit-fiction review on a guarded candidate")
    context = sub.add_parser("context", help="separate offline DistilBERT context follow-up")
    actions = context.add_subparsers(dest="context_action", required=True)
    for name in ("prepare", "validate", "train", "evaluate"):
        action = actions.add_parser(name)
        action.add_argument("--root", type=Path, default=Path.cwd())
        action.add_argument("--experiment", required=True)
        if name != "prepare":
            action.add_argument("--manifest-sha256", required=True)
        else:
            action.add_argument("--draft", action="store_true", help="verify draft counts and prepare the original sample")
        if name == "train":
            action.add_argument("--run", choices=("control", "context200", "context400", "repeat"), required=True)
            action.add_argument("--selection-sha256")
        if name == "evaluate":
            action.add_argument("--stage", choices=("select", "lock", "final"), required=True)
            action.add_argument("--selection-sha256")
            action.add_argument("--lock-sha256")
            action.add_argument("--final-seal-sha256")
    evidence = sub.add_parser("evidence", help="render verified study aggregates")
    evidence_actions = evidence.add_subparsers(dest="evidence_action", required=True)
    render = evidence_actions.add_parser("render")
    render.add_argument("--root", type=Path, default=Path.cwd())
    render.add_argument("--output-id", required=True)
    render.add_argument("--mode", choices=("synthetic", "development", "final"), default="synthetic")
    render.add_argument("--selection", type=Path, help="Slice 5 selection.json")
    render.add_argument("--selection-sha256")
    render.add_argument("--summary", type=Path, help="Slice 6 development-summary.json")
    render.add_argument("--summary-sha256")
    render.add_argument("--final-manifest", type=Path, help="Slice 8 final manifest.json")
    render.add_argument("--final-manifest-sha256")
    args = parser.parse_args(argv)
    if args.command == "context":
        from .context_data import ContextError
        from .context_pilot import command as context_command
        from .evaluation_lock import EvaluationError

        try:
            result = context_command(args)
        except KeyboardInterrupt:
            return 130
        except (ContextError, EvaluationError) as error:
            print(str(error), file=sys.stderr)
            return 1
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, EOFError, ImportError) as error:
            print(f"Context operation failed ({type(error).__name__}). Check local inputs and the follow-up ledger.",
                  file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "demo":
        from .demo import serve_demo

        if not 0 <= args.port <= 65535:
            parser.error("demo port must be between 0 and 65535")
        if (args.candidate is None) != (args.candidate_sha256 is None):
            parser.error("demo candidate selection requires both --candidate and --candidate-sha256")
        if args.review_context and args.candidate is None:
            parser.error("--review-context requires a guarded candidate bundle")
        try:
            if args.candidate is None:
                serve_demo(args.root, args.port)
            else:
                context_options = {"review_context": True} if args.review_context else {}
                serve_demo(args.root, args.port, candidate=args.candidate,
                           candidate_sha256=args.candidate_sha256, **context_options)
        except KeyboardInterrupt:
            return 130
        except OSError:
            print("Unable to start the local demo. Check the port and required local assets.",
                  file=sys.stderr)
            return 1
        except (ValueError, RuntimeError, TypeError, KeyError, ImportError, EOFError):
            print("The candidate bundle could not be verified against its local model and policy.", file=sys.stderr)
            return 1
        return 0
    if args.command == "evidence":
        from .evidence import EvidenceError, render_evidence

        try:
            result = render_evidence(
                args.root, args.output_id, mode=args.mode,
                selection_path=args.selection, selection_sha256=args.selection_sha256,
                summary_path=args.summary, summary_sha256=args.summary_sha256,
                final_manifest_path=args.final_manifest, final_manifest_sha256=args.final_manifest_sha256,
            )
        except EvidenceError as error:
            print(f"Evidence rendering failed. {error}", file=sys.stderr)
            return 1
        except OSError:
            print("Evidence rendering failed. Check access to the local output directory.", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "evaluation":
        from .evaluation_campaign import command
        from .evaluation_lock import EvaluationError

        try:
            print(json.dumps(command(args), indent=2))
        except KeyboardInterrupt:
            print("Evaluation interrupted. Check the ledger before resuming under the same lock.", file=sys.stderr)
            return 130
        except EvaluationError as error:
            print(str(error), file=sys.stderr)
            return 1
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, EOFError, ImportError) as error:
            print(f"Evaluation failed ({type(error).__name__}). Check the locked inputs and ledger.",
                  file=sys.stderr)
            return 1
        return 0
    if args.command == "transformer":
        from .transformer_run import command
        try:
            result = command(args)
        except KeyboardInterrupt:
            print("Transformer execution interrupted. Verify the retained attempts and checkpoints.", file=sys.stderr)
            return 130
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, EOFError, ImportError) as error:
            # Suppress unexpected third-party messages that can contain private inputs.
            if type(error) is ValueError and error.__traceback__.tb_next is not None:
                import traceback
                origin = traceback.extract_tb(error.__traceback__)[-1].filename
                if origin.endswith(("/transformer_run.py", "/transformer_budget.py", "/transformer_handoff.py",
                                    "/transformer_data.py", "/transformer.py")):
                    print(str(error), file=sys.stderr)
                    return 1
            print(f"Transformer operation failed ({type(error).__name__}). Review the input, runtime and ledger.",
                  file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "classical":
        from .classical import ClassicalError
        from .classical_run import DeadlineReached, run_classical
        try:
            result = run_classical(
                args.root, args.freeze, args.campaign_id,
                source_root=getattr(args, "source_root", None),
                verify=args.classical_action == "verify",
            )
        except DeadlineReached:
            print("Classical execution reached the experiment cap or cutoff.", file=sys.stderr)
            return 130
        except KeyboardInterrupt:
            print("Classical execution interrupted.", file=sys.stderr)
            return 130
        except ClassicalError as error:
            print(str(error), file=sys.stderr)
            return 1
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, EOFError, ImportError) as error:
            print("Classical execution failed (" + type(error).__name__ +
                  "). Check the freeze, pinned runtime, private artifacts, and budget.", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "data":
        import csv
        import tarfile
        from .dataset import inspect_data, prepare_audit, freeze_data, verify_freeze
        try:
            if args.data_action == "inspect":
                result = inspect_data(args.root)
            elif args.data_action == "prepare-audit":
                result = prepare_audit(args.root, args.source_root or args.root)
            elif args.data_action == "freeze":
                result = freeze_data(args.root, args.source_root or args.root, args.decisions)
            else:
                result = verify_freeze(args.root, args.freeze)
            print(json.dumps(result, indent=2))
            return 0
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, EOFError,
                csv.Error, tarfile.TarError) as error:
            # Never echo raw parse values, source IDs, notes, or remote exceptions.
            print("Data preparation failed (" + type(error).__name__ +
                  "). Check archive identity, complete audit decisions, and local data paths.", file=sys.stderr)
            return 1
    from .config import RunConfig, load_config
    config = load_config(args.config) if args.config else RunConfig()
    if args.device:
        config = replace(config, device=args.device)
    try:
        if args.command == "doctor":
            from .runtime import doctor
            result = doctor(config, args.root)
            print(json.dumps(result, indent=2))
            return 0 if result["python_supported"] and result["requested_device_available"] and not result["profile_errors"] and all(result["versions"].values()) else 1
        if args.command == "budget-summary":
            from .accounting import budget_summary
            result = budget_summary(config.paths(args.root)["artifact_dir"])
        else:
            from .smoke import run_offline, run_pretrained, resume_probe
            if args.stage == "resume":
                if args.resume_dir is None:
                    parser.error("--resume-dir is required for resume")
                result = resume_probe(config, args.root, args.source_root, args.resume_dir)
            else:
                result = (run_offline if args.stage == "offline" else run_pretrained)(
                    config, args.root, args.source_root,
                )
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        # Library diagnostics contain metadata only. Avoid arbitrary remote/API messages.
        print("Execution failed (" + type(error).__name__ + "). Check the selected profile and private logs.",
              file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
