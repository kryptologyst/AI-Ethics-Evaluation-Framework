#!/usr/bin/env python3
"""Main script for AI Ethics Evaluation Framework."""

import argparse
import json
import logging
from pathlib import Path

from src.framework import AIEthicsEvaluationFramework
from src.viz.plots import EthicsVisualizer


def main():
    """Main function to run the AI Ethics Evaluation Framework."""
    parser = argparse.ArgumentParser(
        description="AI Ethics Evaluation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file",
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for results",
    )
    
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate visualizations",
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    args = parser.parse_args()
    
    # Set up logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    logger = logging.getLogger(__name__)
    logger.info("Starting AI Ethics Evaluation Framework")
    
    try:
        # Initialize framework
        framework = AIEthicsEvaluationFramework(args.config)
        
        # Run complete evaluation
        results = framework.run_complete_evaluation()
        
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save results
        results_file = output_dir / "evaluation_results.json"
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Results saved to {results_file}")
        
        # Generate summary report
        summary = framework.get_summary_report()
        summary_file = output_dir / "summary_report.json"
        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info(f"Summary report saved to {summary_file}")
        
        # Generate visualizations if requested
        if args.visualize:
            logger.info("Generating visualizations")
            visualizer = EthicsVisualizer(str(output_dir / "plots"))
            visualizer.create_comprehensive_report(results)
        
        logger.info("AI Ethics Evaluation Framework completed successfully")
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        raise


if __name__ == "__main__":
    main()
