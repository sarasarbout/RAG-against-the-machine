import ast

code = """
print("Hello")
len("Python")
sum([1, 2, 3])
"""
count = 0
tree = ast.parse(code)
for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        print(node.func.id)
print(count)