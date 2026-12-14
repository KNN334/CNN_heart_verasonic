"""Rebuild the author example, raw-data results and offline viewer."""
import check_outputs
import evaluate
import inference
import reconstruct
import report
import sensitivity


if __name__ == "__main__":
    inference.run_demo()
    reconstruct.main()
    evaluate.main()
    sensitivity.main()
    report.main()
    check_outputs.main()
