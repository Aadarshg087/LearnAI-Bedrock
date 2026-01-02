from pydantic import BaseModel

class User:
    def __init__(self, name: str, age: int, email: str):
        self.name = name
        self.age = age
        self.email = email


class Student(BaseModel):
    name: str
    age: int
    email: str
    
    def getData(self):
        return f"{self.name} {self.age} {self.email}"

user = User(name="Bob", age="twenty", email="bob@example.com")
student = Student(name="Alice", age=20, email="alice@example.com")


print(user.age)
print(student.getData())
print(type(student.age))