#!/usr/bin/env python3
"""Example script demonstrating the AI Ethics Evaluation Framework."""

import logging
from pathlib import Path

from src.framework import AIEthicsEvaluationFramework
from src.viz.plots import EthicsVisualizer


def main():
    """Run a simple example of the AI Ethics Evaluation Framework."""
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    logger = logging.getLogger(__name__)
    logger.info("Starting AI Ethics Evaluation Framework Example")
    
    try:
        # Initialize the framework
        framework = AIEthicsEvaluationFramework("configs/default.yaml")
        
        # Run complete evaluation
        logger.info("Running complete evaluation...")
        results = framework.run_complete_evaluation()
        
        # Print summary
        summary = framework.get_summary_report()
        
        print("\n" + "="*60)
        print("AI ETHICS EVALUATION FRAMEWORK - SUMMARY REPORT")
        print("="*60)
        
        print(f"\nDataset Information:")
        dataset_info = summary["dataset_info"]
        print(f"  - Samples: {dataset_info['n_samples']}")
        print(f"  - Features: {dataset_info['n_features']}")
        print(f"  - Classes: {dataset_info['n_classes']}")
        print(f"  - Sensitive Attributes: {', '.join(dataset_info['sensitive_attributes'])}")
        
        print(f"\nModel Information:")
        model_info = summary["model_info"]
        print(f"  - Type: {model_info['type']}")
        print(f"  - Parameters: {model_info['parameters']}")
        
        print(f"\nPerformance Metrics:")
        performance = summary["performance"]
        for metric, value in performance.items():
            print(f"  - {metric.title()}: {value:.4f}")
        
        print(f"\nFairness Summary:")
        fairness_summary = summary["fairness_summary"]
        for metric, value in fairness_summary.items():
            if isinstance(value, (int, float)):
                print(f"  - {metric.replace('_', ' ').title()}: {value:.4f}")
        
        print(f"\nExplainability Summary:")
        explainability_summary = summary["explainability_summary"]
        if "method_names" in explainability_summary:
            print(f"  - Methods Used: {', '.join(explainability_summary['method_names'])}")
        
        # Generate visualizations
        logger.info("Generating visualizations...")
        visualizer = EthicsVisualizer("assets")
        visualizer.create_comprehensive_report(results, "example_evaluation")
        
        print(f"\nVisualizations saved to: assets/")
        print(f"Results saved to: data/processed/")
        
        print("\n" + "="*60)
        print("EVALUATION COMPLETED SUCCESSFULLY")
        print("="*60)
        
        print("\n⚠️  IMPORTANT REMINDERS:")
        print("  - This framework is for research and educational purposes only")
        print("  - XAI outputs may be unstable or misleading")
        print("  - Not a substitute for human judgment")
        print("  - Do not use for regulated decisions without human review")
        
    except Exception as e:
        logger.error(f"Error in example execution: {e}")
        raise


if __name__ == "__main__":
    main()
