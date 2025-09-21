
#!/usr/bin/env python3
"""
MASTER EXECUTION SCRIPT - Tamil Sarcasm Detection
Run this script to execute the complete pipeline
"""

import subprocess
import sys
import os
from datetime import datetime

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n🔄 {description}")
    print(f"Command: {command}")

    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        print(f"✅ Success: {description}")
        if result.stdout:
            print(f"Output: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {description}")
        print(f"Error: {e.stderr}")
        return False

def main():
    """Master execution pipeline"""
    print("🚀 TAMIL SARCASM DETECTION - MASTER PIPELINE")
    print("=" * 60)
    print(f"📅 Started: {datetime.now()}")
    print()

    # Check if dataset exists
    if not os.path.exists('pure_tamil_sarcasm_dataset.csv'):
        print("❌ Dataset not found!")
        print("💡 Please ensure 'pure_tamil_sarcasm_dataset.csv' exists")
        return False

    print("✅ Dataset found: pure_tamil_sarcasm_dataset.csv")

    # Execution steps
    steps = [
        ("python verify_data.py", "Verifying dataset"),
        ("python test_components.py", "Testing components"),
        ("python simple_trainer.py", "Training simple model"),
        ("python advanced_trainer.py", "Training advanced model"),
    ]

    success_count = 0

    for command, description in steps:
        if run_command(command, description):
            success_count += 1
        else:
            print(f"\n⚠️  Step failed: {description}")
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                break

    print(f"\n📊 PIPELINE SUMMARY")
    print(f"Completed steps: {success_count}/{len(steps)}")

    if success_count == len(steps):
        print("🎉 All steps completed successfully!")
        print("\n🚀 Ready to deploy:")
        print("1. Run: python api_server.py")
        print("2. Run: python deploy_model.py")
        print("3. Test your Tamil sarcasm detector!")
    else:
        print("⚠️  Some steps failed. Check error messages above.")

    print(f"\n📅 Finished: {datetime.now()}")

if __name__ == "__main__":
    main()
