import pandas as pd
import numpy as np
import os
import random

def generate_data(num_courses=200, num_teachers=50, num_transactions=5000):
    # Set random seed for reproducibility
    np.random.seed(42)
    random.seed(42)

    # Ensure data directory exists
    os.makedirs('data', exist_ok=True)

    # --- Generate Teachers Data ---
    teacher_ids = [f'T{str(i).zfill(3)}' for i in range(1, num_teachers + 1)]
    categories = ['Technology', 'Business', 'Design', 'Marketing', 'Health']
    
    teachers_data = {
        'TeacherID': teacher_ids,
        'Expertise': np.random.choice(categories, num_teachers),
        'YearsOfExperience': np.random.randint(1, 25, num_teachers),
        'TeacherRating': np.round(np.random.uniform(3.0, 5.0, num_teachers), 1)
    }
    df_teachers = pd.DataFrame(teachers_data)
    df_teachers.to_csv('data/teachers.csv', index=False)

    # --- Generate Courses Data ---
    course_ids = [f'C{str(i).zfill(4)}' for i in range(1, num_courses + 1)]
    course_types = ['Video', 'Interactive', 'Text-based', 'Live']
    course_levels = ['Beginner', 'Intermediate', 'Advanced']
    
    courses_data = {
        'CourseID': course_ids,
        'TeacherID': np.random.choice(teacher_ids, num_courses), # Assign courses to teachers
        'CourseCategory': np.random.choice(categories, num_courses), # Might differ from teacher expertise
        'CourseType': np.random.choice(course_types, num_courses),
        'CourseLevel': np.random.choice(course_levels, num_courses, p=[0.5, 0.3, 0.2]),
        'CoursePrice': np.round(np.random.uniform(19.99, 199.99, num_courses), 2),
        'CourseDuration': np.random.randint(2, 50, num_courses), # in hours
        'CourseRating': np.round(np.random.uniform(3.5, 5.0, num_courses), 1)
    }
    
    # Adjust price based on level
    for i in range(num_courses):
        if courses_data['CourseLevel'][i] == 'Advanced':
            courses_data['CoursePrice'][i] += 50
        elif courses_data['CourseLevel'][i] == 'Intermediate':
            courses_data['CoursePrice'][i] += 20
            
    df_courses = pd.DataFrame(courses_data)
    df_courses.to_csv('data/courses.csv', index=False)

    # --- Generate Transactions Data ---
    transaction_ids = [f'TRX{str(i).zfill(6)}' for i in range(1, num_transactions + 1)]
    
    # We want more transactions for highly rated / cheaper courses to make it realistic
    # Let's create a weighted probability for course selection
    base_probs = df_courses['CourseRating'] / df_courses['CoursePrice']
    probs = base_probs / base_probs.sum()
    
    selected_courses = np.random.choice(course_ids, num_transactions, p=probs)
    
    # Generate dates over the last year
    dates = pd.to_datetime('2023-01-01') + pd.to_timedelta(np.random.randint(0, 365, num_transactions), unit='D')
    
    # Map course prices to the selected courses
    price_map = df_courses.set_index('CourseID')['CoursePrice'].to_dict()
    amounts = [price_map[cid] for cid in selected_courses]
    
    # Add some random discounts/variations to amounts
    amounts = [amt * np.random.choice([1.0, 0.9, 0.8, 0.5]) for amt in amounts]
    
    transactions_data = {
        'TransactionID': transaction_ids,
        'CourseID': selected_courses,
        'TransactionDate': dates,
        'Amount': np.round(amounts, 2)
    }
    df_transactions = pd.DataFrame(transactions_data)
    df_transactions.to_csv('data/transactions.csv', index=False)

    print(f"Generated {num_courses} courses, {num_teachers} teachers, and {num_transactions} transactions in data/ directory.")

if __name__ == '__main__':
    generate_data()
