class PromptBuilder:

    @staticmethod
    def build_promotion_prompt(employee_data: dict):

        prompt = f"""
You are an HR promotion reasoning assistant.

Analyze the employee profile below and determine whether the employee deserves promotion.

Employee Information:
- Name: {employee_data.get("name")}
- Experience: {employee_data.get("experience")}
- Performance Rating: {employee_data.get("performance_rating")}
- Leadership Score: {employee_data.get("leadership_score")}
- Projects Completed: {employee_data.get("projects_completed")}
- Attendance: {employee_data.get("attendance")}

Provide:
1. Promotion Decision
2. Reasoning
3. Risk Factors
4. Confidence Score
"""

        return prompt.strip()