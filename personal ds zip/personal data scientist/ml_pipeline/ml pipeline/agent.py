class ReActAgent:

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def run(self, df, target):

        print("\n🧠 THINK: Understanding dataset...")

        self.pipeline.df = df
        self.pipeline.target_column = target

        print("⚙️ ACT: Training models...")
        self.pipeline.train()

        print("👀 OBSERVE: Evaluating results...")
        result = self.pipeline.evaluate()

        print("🔁 VALIDATE: Cross-validating model...")
        self.pipeline.cross_validate()

        print("📊 BASELINE: Computing baseline score...")
        baseline = self.pipeline.baseline()

        print("🧠 THINK: Generating report...")
        report = self.pipeline.automl_report()
        report["baseline"] = baseline

        return result, report
