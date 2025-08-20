import re
import sys
import os


def update_xml_file(filename):
    """
    Reads an XML file, updates specific patterns, and overwrites the original file.

    The function performs two main updates:
    1. Removes the leading '...' from '<package name="...' attributes.
    2. Removes the leading '../' from 'filename="../' attributes.

    Args:
        filename (str): The path to the XML file to be updated.
    """
    # Check if the file exists
    if not os.path.exists(filename):
        print(f"Error: The file '{filename}' was not found.")
        return

    print(f"Reading and updating file: {filename}")

    # Use a temporary file for safe in-place editing
    temp_filename = filename + '.temp'

    try:
        # Open the original file for reading
        with open(filename, 'r', encoding='utf-8') as infile:
            # Open the temporary file for writing
            with open(temp_filename, 'w', encoding='utf-8') as outfile:
                for line in infile:
                    # Process <package name=".scratch.actions-runner-5._work.Quark.Quark.quark.onnx" line-rate="0.6442" branch-rate="0" complexity="0">
                    # and update to <package name="quark.onnx" line-rate="0.6442" branch-rate="0" complexity="0">
                    pattern = r'(<package name=")[^"]*?(quark\.)(".*?>)'
                    pattern = r'(<package name=)([\'"]).*?(quark\..*?)([\'"])'

                    # The replacement string uses backreferences to reassemble the parts.
                    # \1 refers to the first captured group: '<package name="'
                    # \2 refers to the second captured group: 'quark.onnx'
                    # \3 refers to the third captured group: '" line-rate="..." complexity="0">'
                    # The result is '<package name="quark.onnx"...>'
                    replacement = r'\1\2\3\4'

                    modified_line = re.sub(pattern, replacement, line)
                    outfile.write(modified_line)

        # Replace the original file with the temporary one
        os.replace(temp_filename, filename)
        print("File updated successfully.")

    except IOError as e:
        print(f"An error occurred during file processing: {e}")
    finally:
        # Clean up the temporary file if it still exists
        if os.path.exists(temp_filename):
            os.remove(temp_filename)


if __name__ == "__main__":
    # Check if a filename was provided as a command-line argument
    if len(sys.argv) < 2:
        print("Usage: python update_xml.py <your_xml_file.xml>")
        sys.exit(1)

    # Get the filename from the command-line arguments
    xml_file_to_update = sys.argv[1]
    update_xml_file(xml_file_to_update)
