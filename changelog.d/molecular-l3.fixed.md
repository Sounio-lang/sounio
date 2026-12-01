The float mask of a method call that returns a tuple is now computed from the
tuple element types, so a float element of a tuple-returning method keeps its
float register class.
